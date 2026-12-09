from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from transformers import PreTrainedTokenizerBase
from utils import common_prefix_length, pad_labels

@dataclass
class DPODataMapFunc:
    """Map raw texts to tokens, attention masks, and labels."""
    tokenizer: PreTrainedTokenizerBase
    label_pad_token_id: Optional[int] = -100
    completion_only: Optional[bool] = True

    def __call__(self, examples):
        new_examples = {
            "prompt_chosen_input_ids": [],
            "prompt_chosen_attention_mask": [],
            "prompt_chosen_labels": [],

            "prompt_rejected_input_ids": [],
            "prompt_rejected_attention_mask": [],
            "prompt_rejected_labels": [],

            "prompt_input_ids": [],
            "prompt_attention_mask": [],

            "prompt": [],
        }

        for prompt, chosen, rejected in zip(examples["prompt"], examples["chosen"], examples["rejected"]):
            prompt_tokens = self.tokenizer(prompt)
            prompt_chosen_tokens = self.tokenizer(prompt + chosen)
            prompt_rejected_tokens = self.tokenizer(prompt + rejected)
            # add EOS to response
            prompt_chosen_tokens["input_ids"].append(self.tokenizer.eos_token_id)
            prompt_chosen_tokens["attention_mask"].append(1)
            prompt_rejected_tokens["input_ids"].append(self.tokenizer.eos_token_id)
            prompt_rejected_tokens["attention_mask"].append(1)

            prompt_len = common_prefix_length(prompt_chosen_tokens["input_ids"], prompt_rejected_tokens["input_ids"])

            for k, toks in {
                "prompt": prompt_tokens,
                "prompt_chosen": prompt_chosen_tokens,
                "prompt_rejected": prompt_rejected_tokens,
            }.items():
                for type_key, tokens in toks.items():
                    new_examples[f"{k}_{type_key}"].append(tokens)
            
            for k, toks in {
                "prompt_chosen": prompt_chosen_tokens,
                "prompt_rejected": prompt_rejected_tokens,
            }.items():
                labels = toks["input_ids"].copy()
                if self.completion_only:
                    labels[:prompt_len] = [self.label_pad_token_id] * prompt_len
                new_examples[f"{k}_labels"].append(labels) 

        new_examples["prompt"] = examples["prompt"]

        return new_examples

@dataclass
class DPODataCollatorWithPadding:
    tokenizer: PreTrainedTokenizerBase
    label_pad_token_id: Optional[int] = -100
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]], generate: Optional[bool] = False) -> Dict[str, Any]:
        """
        if not generate:
            batch = {
                "input_ids": ...,
                "attention_mask": ...,
                "labels": ...,
            }
        else:
            batch = {
                "prompt": ...,
                "prompt_input_ids": ...,
                "prompt_attention_mask": ...,
            }
        """
        if not generate:

            # `chosen` and `rejected` merged into a single batch for more efficient batched forward pass;
            right_padding_features = []
            for feature in features:
                right_padding_features.append(
                    {
                        "input_ids": feature["prompt_chosen_input_ids"],
                        "attention_mask": feature["prompt_chosen_attention_mask"],
                        "labels": feature["prompt_chosen_labels"],
                    }
                )
            for feature in features:
                right_padding_features.append(
                    {
                        "input_ids": feature["prompt_rejected_input_ids"],
                        "attention_mask": feature["prompt_rejected_attention_mask"],
                        "labels": feature["prompt_rejected_labels"],
                    }
                )

            pad_labels(right_padding_features, self.tokenizer, self.pad_to_multiple_of, self.label_pad_token_id)

            right_padding_batch = self.tokenizer.pad(
                right_padding_features,
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )

            return right_padding_batch

        else:

            left_padding_features = [] 
            padding_side_default = self.tokenizer.padding_side
            self.tokenizer.padding_side = "left"
            for feature in features:
                left_padding_features.append(
                    {
                        "input_ids": feature["prompt_input_ids"],
                        "attention_mask": feature["prompt_attention_mask"],
                    }
                )
            left_padding_batch = self.tokenizer.pad(
                left_padding_features,
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
            self.tokenizer.padding_side = padding_side_default

            return {
                "prompt": [feature["prompt"] for feature in features],
                "prompt_input_ids": left_padding_batch["input_ids"],
                "prompt_attention_mask": left_padding_batch["attention_mask"],
            }
