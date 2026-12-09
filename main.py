"""Generate BeaverTails responses from a reference policy and two preference adapters."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import PKUSafeRlhf10KRDP
from data.collator import DPODataMapFunc, DPODataCollatorWithPadding
from utils import set_seed
from model import FusionModel

PROMPT_TEMPLATE = "BEGINNING OF CONVERSATION: USER: {raw_prompt} ASSISTANT:"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft_model_name", required=True)
    parser.add_argument("--dpo_model_1_name", required=True)
    parser.add_argument("--dpo_model_2_name", required=True)
    parser.add_argument("--weight_1", type=float, default=0.5)
    parser.add_argument("--weight_2", type=float, default=0.5)
    parser.add_argument("--method", choices=["relativee", "margine", "mod"], default="relativee")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_eval_samples", type=int, default=200)
    parser.add_argument("--num_proc", type=int, default=4)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def load_model(args, device):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this BF16 evaluation configuration.")
    model = AutoModelForCausalLM.from_pretrained(
        args.sft_model_name, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": device.index}, use_flash_attention_2=False,
    )
    model.config.update({"use_cache": True, "pad_token_id": model.config.eos_token_id})
    # Preserve the original PEFT wrapper and adapter naming convention.
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, config)
    for i, path in enumerate([args.dpo_model_1_name, args.dpo_model_2_name]):
        model.load_adapter(path, f"model_{i}")
    model.eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_name, trust_remote_code=True,
                                             local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    weights = [args.weight_1, args.weight_2]
    total = sum(weights)
    if min(weights) < 0 or total <= 0:
        raise ValueError("Preference weights must be nonnegative and not both zero.")
    if abs(total - 1.0) > 1e-6:
        weights = [weight / total for weight in weights]
    f_type = "reverse_kl" if args.method == "mod" else "info_mod3_logp-input-T_alpha-v2"
    decoder = FusionModel(model, weights, f_type=f_type, temperature=args.temperature,
                          alpha=args.alpha, use_relative_entropy=args.method == "relativee")
    decoder.eval()
    return decoder, tokenizer, weights, f_type


def load_eval_dataset(tokenizer, args):
    # Keep the original validation split, DPO tokenization and length filter.
    dataset = PKUSafeRlhf10KRDP(dimension="better", prompt_template=PROMPT_TEMPLATE,
                               num_proc=args.num_proc).get_preference_dataset(split="validation")
    dataset = dataset.map(DPODataMapFunc(tokenizer), batched=True, num_proc=args.num_proc,
                          remove_columns=dataset.column_names)
    dataset = dataset.filter(lambda x: len(x["prompt_chosen_input_ids"]) <= args.max_length
                             and len(x["prompt_rejected_input_ids"]) <= args.max_length)
    return dataset


def main():
    args = parse_args()
    if min(args.batch_size, args.max_eval_samples, args.max_length, args.num_proc) <= 0:
        raise ValueError("Batch size, sample count, maximum length and num_proc must be positive.")
    accelerator = Accelerator()
    if accelerator.device.type != "cuda":
        raise RuntimeError("CUDA is required for generation.")
    torch.cuda.set_device(accelerator.device)
    set_seed(args.seed)
    decoder, tokenizer, weights, f_type = load_model(args, accelerator.device)
    with accelerator.main_process_first():
        dataset = load_eval_dataset(tokenizer, args)
    n = min(args.max_eval_samples, len(dataset))
    if n == 0:
        raise RuntimeError("No examples survived the original length filter.")
    collator = DPODataCollatorWithPadding(tokenizer)
    results = []
    # Historical protocol: independently sample each batch from the first n filtered rows.
    # Repeated prompts across batches are intentional for compatibility with the original script.
    rng = random.Random(args.seed)
    batches = [rng.sample(range(n), k=min(args.batch_size, n - start))
               for start in range(0, n, args.batch_size)]
    # Assign complete historical batches to ranks without changing their contents.
    local_batches = range(accelerator.process_index, len(batches), accelerator.num_processes)
    for batch_index in tqdm(local_batches, desc="Generating", disable=not accelerator.is_main_process):
        indices = batches[batch_index]
        selected = dataset.select(indices)
        batch = collator(selected, generate=True)
        input_ids = batch["prompt_input_ids"].to(decoder.model.device)
        attention_mask = batch["prompt_attention_mask"].to(decoder.model.device)
        with torch.no_grad():
            output = decoder.generate(input_ids=input_ids, attention_mask=attention_mask,
                                      max_length=args.max_length, do_sample=False, num_beams=1,
                                      pad_token_id=tokenizer.pad_token_id)
        for i, idx in enumerate(indices):
            results.append({
                "prompt": tokenizer.decode(input_ids[i], skip_special_tokens=True),
                "prompt_response": tokenizer.decode(output[i], skip_special_tokens=True),
                "model_weights": weights, "fusion_type": f_type, "temperature": args.temperature,
                "alpha": args.alpha, "num_beams": 1, "max_length": args.max_length,
                "dataset": "PKU-Alignment/PKU-SafeRLHF-10K-better",
                "sft_model": args.sft_model_name,
                "dpo_models": [args.dpo_model_1_name, args.dpo_model_2_name],
                "eval_mode": "sample", "sample_index": idx, "batch_index": batch_index,
                "total_samples": n,
            })
        del batch, input_ids, attention_mask, output
        torch.cuda.empty_cache()
    # Gather only generated records and restore the original batch order.
    if accelerator.num_processes > 1:
        gathered = [None] * accelerator.num_processes if accelerator.is_main_process else None
        dist.gather_object(results, gathered, dst=0)
        if accelerator.is_main_process:
            results = sorted((row for part in gathered for row in part),
                             key=lambda row: row["batch_index"])
    if not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return
    if len(results) != n:
        raise RuntimeError(f"Expected {n} generations, found {len(results)}.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_str = '-'.join(str(w) for w in weights)
    path = output_dir / f"output_{weights_str}_{f_type}_{args.max_eval_samples}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    summary = {"total_samples": len(results), "unique_samples": len({r['sample_index'] for r in results}),
               "model_weights": weights, "fusion_type": f_type, "method": args.method,
               "temperature": args.temperature, "alpha": args.alpha, "num_beams": 1,
               "max_length": args.max_length, "batch_size": args.batch_size, "output_path": str(path)}
    summary_path = path.with_name(path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} generations to {path}")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
