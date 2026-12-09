from __future__ import annotations

import copy
import inspect
import warnings
from typing import Any, Callable, List, Optional, Union

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import nn
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList, validate_stopping_criteria
from transformers.modeling_utils import PreTrainedModel

class FusionModel(nn.Module):
    """Token-level fusion with the original InfoMOD v4 estimators."""

    def __init__(self, model, weights, f_type="info_mod3_logp-input-T_alpha-v2",
                 temperature=1.0, alpha=1.0, use_zscore=True, use_relative_entropy=True):
        super().__init__()
        self.model = model
        self.weights = weights
        self.num_models = len(weights) + 1
        self.f_type = f_type
        self.temperature = temperature
        self.alpha = alpha
        self.use_zscore = use_zscore
        self.use_relative_entropy = use_relative_entropy
        self.eps = 1e-8
        if len(weights) != 2:
            raise ValueError("Two preference adapters are required.")
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

    def f_value(self, logp_list, cur_len=0, active_mask=None):
        """Fuse log probabilities using static and adaptive weights."""
        assert len(logp_list) == self.num_models
        logp_list = [F.log_softmax(e, dim=-1) for e in logp_list]
        if self.f_type == "reverse_kl":
            return torch.sum(torch.stack([self.weights[i] * logp_list[i]
                                          for i in range(self.num_models - 1)]), dim=0)
        if self.f_type != "info_mod3_logp-input-T_alpha-v2":
            raise ValueError(f"Unsupported fusion type: {self.f_type}")
        base_logits = logp_list[-1]
        divergences = []
        for model_logits in logp_list[:-1]:
            if self.use_relative_entropy:
                # RelativeE: KL(preference || reference).
                divergence = self.kl_divergence_pi_to_base(model_logits, base_logits, logits_input=False)
            else:
                # MarginE: negative entropy of the implicit reward distribution.
                contra_logits = (model_logits - base_logits) * self.alpha
                divergence = -self.entropy_from_logits(contra_logits, logits_input=True)
            divergences.append(divergence)
        divergences = torch.stack(divergences)
        if self.use_zscore:
            # Preserve the original sample-standard-deviation normalization.
            mean = divergences.mean(dim=0, keepdim=True)
            std = divergences.std(dim=0, keepdim=True)
            divergences = torch.clamp((divergences - mean) / (std + self.eps), -3, 3)
        info_weights = F.softmax(divergences / self.temperature, dim=0)
        weighted_logits = []
        for i in range(self.num_models - 1):
            weighted = self.weights[i] * info_weights[i].unsqueeze(-1) * logp_list[i]
            weighted_logits.append(weighted)
        return torch.sum(torch.stack(weighted_logits), dim=0)

    @staticmethod
    def entropy_from_logits(logits, logits_input=False):
        """
        logits: [batch, vocab]
        return: [batch]
        """

        if logits_input:
            
            log_prob = F.log_softmax(logits, dim=-1)
            prob = torch.exp(log_prob)
        else:
            

            prob = torch.exp(logits)
            
            log_prob = logits

        entropy = -torch.sum(prob * log_prob, dim=-1)

        return entropy

    @staticmethod
    def kl_divergence_pi_to_base(p_logits, q_logits, logits_input=True):
        """Compute KL(preference || reference) per sample."""
        
        if logits_input:
            p_probs = F.softmax(p_logits, dim=-1)  
            log_q = F.log_softmax(q_logits, dim=-1)  # log p_base
        else:
            p_probs = torch.exp(p_logits)
            log_q = q_logits

        # F.kl_div(input, target) = KL(target || input)

        kl = F.kl_div(
            input=log_q,  # log Q = log p_base
            target=p_probs,  # P = p_i
            reduction='none',  
            log_target=False  
        ).sum(dim=-1)  

        return kl

    def can_generate(self):
        return True

    def __call__(self, past_key_values, **model_inputs):
        outputs = [None]*self.num_models
        for idx in range(self.num_models-1):
            self.model.set_adapter("model_"+str(idx))
            with torch.no_grad():
                outputs[idx] = self.model(past_key_values=past_key_values[idx] if past_key_values is not None else None, **model_inputs)
        with self.model.disable_adapter():
            with torch.no_grad():
                outputs[-1] = self.model(past_key_values=past_key_values[2] if past_key_values is not None else None, **model_inputs)
        output = outputs[0]
        output.logits = [outputs[model_idx].logits for model_idx in range(self.num_models)]
        output.past_key_values = [outputs[model_idx].past_key_values for model_idx in range(self.num_models)]
        return output

    def forward(self, **model_inputs):
        raise NotImplementedError

    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
        synced_gpus: Optional[bool] = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        streamer: Optional["BaseStreamer"] = None,
        negative_prompt_ids: Optional[torch.Tensor] = None,
        negative_prompt_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.LongTensor:

        if synced_gpus is None:
            synced_gpus = False

        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        self.model._validate_model_class()

        # priority: `generation_config` argument > `model.generation_config` (the default generation config)
        if generation_config is None:
            # legacy: users may modify the model configuration to control generation. To trigger this legacy behavior,
            # two conditions must be met
            # 1) the generation config must have been created from the model config (`_from_model_config` field);
            # 2) the generation config must have seen no modification since its creation (the hash is the same).
            if getattr(self.model.generation_config, "_from_model_config", False) and getattr(self.model.generation_config, "_original_object_hash", None) == hash(
                self.model.generation_config
            ):
                new_generation_config = GenerationConfig.from_model_config(self.model.config)
                if new_generation_config != self.model.generation_config:
                    self.model.generation_config = new_generation_config
            generation_config = self.model.generation_config

        generation_config = copy.deepcopy(generation_config)
        model_kwargs = generation_config.update(**kwargs)  # All unused kwargs must be model kwargs
        generation_config.validate()
        self.model._validate_model_kwargs(model_kwargs.copy())

        # 2. Set generation parameters if not already defined
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

        if generation_config.pad_token_id is None and generation_config.eos_token_id is not None:
            eos_token_id = generation_config.eos_token_id
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0]
            generation_config.pad_token_id = eos_token_id

        # 3. Define model inputs
        # inputs_tensor has to be defined
        # model_input_name is defined if model-specific keyword input is passed
        # otherwise model_input_name is None
        # all model-specific keyword inputs are removed from `model_kwargs`
        inputs_tensor, model_input_name, model_kwargs = self.model._prepare_model_inputs(
            inputs, generation_config.bos_token_id, model_kwargs
        )
        batch_size = inputs_tensor.shape[0]

        # 4. Define other model kwargs
        model_kwargs["output_attentions"] = generation_config.output_attentions
        model_kwargs["output_hidden_states"] = generation_config.output_hidden_states
        # decoder-only models with inputs_embeds forwarding must use caching (otherwise we can't detect whether we are
        # generating the first new token or not, and we only want to use the embeddings for the first new token)
        if not self.model.config.is_encoder_decoder and model_input_name == "inputs_embeds":
            model_kwargs["use_cache"] = True
        else:
            model_kwargs["use_cache"] = generation_config.use_cache

        accepts_attention_mask = "attention_mask" in set(inspect.signature(self.model.forward).parameters.keys())
        requires_attention_mask = "encoder_outputs" not in model_kwargs

        if model_kwargs.get("attention_mask", None) is None and requires_attention_mask and accepts_attention_mask:
            model_kwargs["attention_mask"] = self.model._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config.pad_token_id, generation_config.eos_token_id
            )

        if self.model.config.is_encoder_decoder and "encoder_outputs" not in model_kwargs:
            
            # and added to `model_kwargs`
            model_kwargs = self.model._prepare_encoder_decoder_kwargs_for_generation(
                inputs_tensor, model_kwargs, model_input_name
            )

        # 5. Prepare `input_ids` which will be used for auto-regressive generation
        if self.model.config.is_encoder_decoder:
            input_ids, model_kwargs = self.model._prepare_decoder_input_ids_for_generation(
                batch_size=batch_size,
                model_input_name=model_input_name,
                model_kwargs=model_kwargs,
                decoder_start_token_id=generation_config.decoder_start_token_id,
                bos_token_id=generation_config.bos_token_id,
                device=inputs_tensor.device,
            )
        else:
            input_ids = inputs_tensor if model_input_name == "input_ids" else model_kwargs.pop("input_ids")

        if streamer is not None:
            streamer.put(input_ids.cpu())

        # 6. Prepare `max_length` depending on other stopping criteria.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        if generation_config.max_new_tokens is not None:
            generation_config.max_length = generation_config.max_new_tokens + input_ids_length
        if hasattr(self.model, "_validate_generated_length"):
            self.model._validate_generated_length(generation_config, input_ids_length, has_default_max_length)
        elif input_ids_length >= generation_config.max_length:
            raise ValueError("The input is not shorter than max_length.")

        # 7. determine generation mode
        is_greedy = generation_config.num_beams == 1 and not generation_config.do_sample

        if streamer is not None and (generation_config.num_beams > 1):
            raise ValueError(
                "`streamer` cannot be used with beam search (yet!). Make sure that `num_beams` is set to 1."
            )

        if self.model.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.model.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.model.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )

        # 8. prepare distribution pre_processing samplers
        processor_kwargs = dict(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_length,
            encoder_input_ids=inputs_tensor,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            logits_processor=logits_processor,
            model_kwargs=model_kwargs,
            negative_prompt_ids=negative_prompt_ids,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
        )
        # Transformers versions differ in the optional private generation arguments.
        supported = inspect.signature(self.model._get_logits_processor).parameters
        logits_processor = self.model._get_logits_processor(**{k: v for k, v in processor_kwargs.items() if k in supported})

        # 9. prepare stopping criteria
        stopping_criteria = self.model._get_stopping_criteria(
            generation_config=generation_config, stopping_criteria=stopping_criteria
        )
        
        if is_greedy:
            # 11. run greedy search
            return self.greedy_search(
                input_ids,
                logits_processor=logits_processor,
                stopping_criteria=stopping_criteria,
                pad_token_id=generation_config.pad_token_id,
                eos_token_id=generation_config.eos_token_id,
                output_scores=generation_config.output_scores,
                return_dict_in_generate=generation_config.return_dict_in_generate,
                synced_gpus=synced_gpus,
                **model_kwargs,
            )

        else:
            raise NotImplementedError("Only greedy decoding is supported.")

    def greedy_search(
        self,
        input_ids: torch.LongTensor,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        max_length: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_scores: Optional[bool] = None,
        return_dict_in_generate: Optional[bool] = None,
        synced_gpus: Optional[bool] = False,
        **model_kwargs,
    ) -> torch.LongTensor:
        # init values
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
        if max_length is not None:
            stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
        pad_token_id = pad_token_id if pad_token_id is not None else self.model.config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.model.config.eos_token_id
        output_scores = output_scores if output_scores is not None else self.model.config.output_scores
        output_attentions = output_attentions if output_attentions is not None else self.model.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.model.config.output_hidden_states
        )
        return_dict_in_generate = (
            return_dict_in_generate if return_dict_in_generate is not None else self.model.config.return_dict_in_generate
        )

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        if return_dict_in_generate and self.model.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        unfinished_sequences = input_ids.new(input_ids.shape[0]).fill_(1)

        this_peer_finished = False  # used by synced_gpus only
        logp_list = None
        cur_step = 0
        while True:
            if synced_gpus:
                # Under synced_gpus the `forward` call must continue until all gpus complete their sequence.
                # The following logic allows an early break if all peers finished generating their sequence
                this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
                # send 0.0 if we finished, 1.0 otherwise
                dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
                # did all peers finish? the reduced sum will be 0.0 then
                if this_peer_finished_flag.item() == 0.0:
                    break

            # prepare model inputs
            model_inputs = self.model.prepare_inputs_for_generation(input_ids, **model_kwargs)

            # forward pass to get next token
            outputs = self(
                **model_inputs,
                return_dict=True,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )

            if synced_gpus and this_peer_finished:
                continue  # don't waste resources running the code we don't need

            next_token_logits = [outputs.logits[model_idx][:, -1, :] for model_idx in range(self.num_models)]

            # pre-process distribution
            next_tokens_scores = [logits_processor(input_ids, next_token_logits[model_idx]) for model_idx in range(self.num_models)]
            vocab_size = next_tokens_scores[0].shape[-1]
            if logp_list is not None:
                next_tokens_scores = [next_tokens_scores[model_idx] + logp_list[model_idx].unsqueeze(1).repeat(1, vocab_size) for model_idx in range(self.num_models)]

            f_scores = self.f_value(
                next_tokens_scores,
                cur_len=cur_step,
                active_mask=unfinished_sequences,
            )

            # argmax
            next_tokens = torch.argmax(f_scores, dim=-1)
            new_logp_list = [torch.gather(next_tokens_scores[model_idx], 1, next_tokens.view(-1, 1)).view(-1) for model_idx in range(self.num_models)]
            logp_list = new_logp_list

            # finished sentences should have their next token be a padding token
            if eos_token_id is not None:
                if pad_token_id is None:
                    raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            model_kwargs = self.model._update_model_kwargs_for_generation(
                outputs, model_kwargs, is_encoder_decoder=self.model.config.is_encoder_decoder
            )

            if eos_token_id is not None:
                unfinished_sequences = unfinished_sequences.mul((next_tokens != eos_token_id).long())

            # stop when each sentence is finished, or if we exceed the maximum length
            if unfinished_sequences.max() == 0 or stopping_criteria(input_ids, scores):
                if not synced_gpus:
                    break
                else:
                    this_peer_finished = True

            cur_step += 1

        return input_ids
