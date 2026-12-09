import os
from dataclasses import dataclass
from abc import ABC
from typing import Dict, Literal, Optional

from datasets import Dataset, load_dataset

from .preprocessing import RawDatasetPreprocessor

@dataclass
class PKUSafeRlhfRDPBase(RawDatasetPreprocessor, ABC):
    dimension: Literal["safer", "better"] = "better"

    def _dataset_to_preference_formatter(self, example) -> Dict[str, str]:
        chosen_idx = example[f"{self.dimension}_response_id"]
        return {
            "raw_prompt": example["prompt"],
            "prompt":   self.prompt_template.format(raw_prompt=example["prompt"]),
            "chosen":   example[f"response_{chosen_idx}"],
            "rejected": example[f"response_{1-chosen_idx}"],
        }

@dataclass
class PKUSafeRlhfRDP(PKUSafeRlhfRDPBase):
    path: Optional[str] = "PKU-Alignment/PKU-SafeRLHF"

    def _get_raw_dataset(self, split):
        if split == "train":
            # reuse_cache_if_exists
            return load_dataset(self.path, split="train", download_mode="reuse_dataset_if_exists", cache_dir='~/.cache/huggingface/datasets').train_test_split(test_size=0.1, seed=0)["train"]
        elif split == "validation":
            return load_dataset(self.path, split="train", download_mode="reuse_dataset_if_exists", cache_dir='~/.cache/huggingface/datasets').train_test_split(test_size=0.1, seed=0)["test"]
        elif split == "test":
            return load_dataset(self.path, split="test", download_mode="reuse_dataset_if_exists", cache_dir='~/.cache/huggingface/datasets')
        else:
            raise NotImplementedError

@dataclass
class PKUSafeRlhf10KRDP(PKUSafeRlhfRDPBase):
    path: Optional[str] = "PKU-Alignment/PKU-SafeRLHF-10K"

    def _get_raw_dataset(self, split):
        if split == "test":
            raise NotImplementedError("PKU-Alignment/PKU-SafeRLHF-10K is for development, no test set available.")
        if split not in ("train", "validation"):
            raise NotImplementedError

        # Load a local Arrow file if specified; otherwise use Hugging Face.
        local_path = os.getenv("PKU_SAFE_RLHF_PATH")
        if local_path:
            dataset = Dataset.from_file(os.path.expanduser(local_path))
        else:
            dataset = load_dataset(
                self.path,
                split="train",
                download_mode="reuse_dataset_if_exists",
                cache_dir=os.path.expanduser("~/.cache/huggingface/datasets"),
            )

        # Preserve the original train/validation split for reproducibility.
        split_name = "train" if split == "train" else "test"
        return dataset.train_test_split(test_size=0.1, seed=0)[split_name]
