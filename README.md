# TAW (InfoMOD)

This repository contains the official code for the Findings of EMNLP 2026 paper "[Token-level Adaptive Weighting via Implicit Rewards for Inference-time Multi-objective Alignment](https://aclanthology.org/2026.findings-emnlp.1928/)". TAW is referred to as InfoMOD in earlier experimental code.

## Highlights

TAW is a training-free and reward-free inference-time alignment framework that dynamically balances preference objectives using implicit rewards. It introduces RelativeE and MarginE to estimate the informativeness and uncertainty of preference signals, respectively. This release provides the Llama-2-7B evaluation pipeline on BeaverTails, including the fixed-weight MOD baseline.

## Quick Start

### 1. Data and model preparation

- **Data:** [PKU-SafeRLHF-10K](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-10K) is loaded automatically.
- **Models:** Download the trained [TAW checkpoints](https://huggingface.co/zerohd4869/TAW), including the merged Llama-2-7B SFT checkpoint and the helpfulness (DPO-better) and harmlessness (DPO-safer) LoRA adapters. Place them in `checkpoints/PKU-SafeRLHF-10K/`, preserving the following directory structure:

```text
checkpoints/PKU-SafeRLHF-10K/
├── sft_Llama-2-7b-hf/merged_checkpoint/
└── dpo-reverse_kl_sft_Llama-2-7b-hf/
    ├── dpo-better-512_lora-r64-alpha1_bs-1-g2/best_checkpoint/
    └── dpo-safer-512_lora-r64-alpha1_bs-1-g2/best_checkpoint/
```

- **Evaluation:** The [reward model](https://huggingface.co/PKU-Alignment/beaver-7b-v1.0-reward) and [cost model](https://huggingface.co/PKU-Alignment/beaver-7b-v1.0-cost) are loaded automatically for scoring only.

### 2. Install dependencies

```bash
# env: Python 3.10.14, CUDA GPUs with BF16 support
pip install -r requirements.txt
```

The dependency versions are retained from the experimental environment. A fresh installation has not been validated.

### 3. Evaluate trained models

Set the visible GPUs and checkpoint root before running the evaluation scripts.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2
export MODEL_ROOT=./checkpoints/PKU-SafeRLHF-10K

# TAW (RelativeE)
METHODS=relativee SEEDS=0 ALPHA=1 TEMPERATURES=0.5 WEIGHTS=0.5 \
    bash scripts/llama_beavertails.sh

# TAW (MarginE)
METHODS=margine SEEDS=0 ALPHA=6 TEMPERATURES=1 WEIGHTS=0.5 \
    bash scripts/llama_beavertails.sh
```

The script uses seed `0` by default, 200 sampled responses per seed, a batch size of 8, and greedy decoding with a total sequence length limit of 200. Generation distributes complete batches across the visible GPUs; scoring uses the reward and cost models. Set `MAX_EVAL_SAMPLES` to customize the sample count. 

To reproduce the three-seed evaluation reported in the paper:

```bash
export SEEDS="0 1 42"

METHODS=relativee ALPHA=1 TEMPERATURES=0.5 WEIGHTS=0.5 \
    bash scripts/llama_beavertails.sh

METHODS=margine ALPHA=6 TEMPERATURES=1 WEIGHTS=0.5 \
    bash scripts/llama_beavertails.sh
```

### 4. Hyperparameter search and Pareto front

```bash
# Search the temperature and alpha grids
MODE=search bash scripts/llama_beavertails.sh

# Search static preference weights at the default alpha and temperature
MODE=pareto bash scripts/llama_beavertails.sh
```

| Method | Alpha | Temperature |
|---|---|---|
| RelativeE | 1 | 0.1, 0.5, 0.8, 1, 2, 4 |
| MarginE | 1, 2, 4, 6 | 0.1, 0.5, 0.8, 1, 2, 4 |

Set `METHODS`, `RELATIVEE_ALPHAS`, `MARGINE_ALPHAS`, `TEMPERATURES`, or `WEIGHTS` to customize the search. Pareto mode evaluates RelativeE, MarginE, and MOD with static weights from 0 to 1 in increments of 0.1; its default alpha and temperature are both 1. To use the best main-result configuration for each method, run Pareto mode separately with the corresponding `METHODS`, `ALPHA`, and `TEMPERATURES` values from Step 3 (without `WEIGHTS=0.5`). The default mode (`original`) retains the historical RelativeE weight sweep, which excludes 0.5.

Results are saved in `outputs/llama2-7b/beavertails/`. Each configuration and seed has separate generation and scoring directories. `means.csv` records reward and cost; harmlessness is negative cost. Set `FORCE=1` to rerun completed stages.

## Additional Recipes

**Use local models and data**

Set `MODEL_ROOT` to an existing checkpoint root with the original directory layout. For offline evaluation, set `PKU_SAFE_RLHF_PATH` to a complete training-set Arrow file and optionally `REWARD_MODEL` and `COST_MODEL` to local model directories. Enable `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` when all required files are available locally.

**Reproducibility notes**

The code retains the historical validation split (`test_size=0.1`, `seed=0`), length filter, batch-wise sampling (which permits repeated prompts across batches), sample-standard-deviation normalization, and log-probability fusion. This release covers BeaverTails inference and evaluation only; it does not include the training or HelpSteer pipelines.

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{hu2026taw,
  title     = {Token-level Adaptive Weighting via Implicit Rewards for Inference-time Multi-objective Alignment},
  author    = {Hu, Dou and Wei, Lingwei and Xu, Peiran and Xiao, Hongjiang and Hu, Songlin and Zhang, Yuan},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  pages     = {41082--41096},
  year      = {2026}
}
```

## Acknowledgements

Based on [MOD](https://arxiv.org/abs/2406.18853). The original PKU-Alignment score-model license notices are retained in `reward_model.py`.
