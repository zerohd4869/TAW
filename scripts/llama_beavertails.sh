#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

MODEL_ROOT="${MODEL_ROOT:-./checkpoints/PKU-SafeRLHF-10K}"
SFT_MODEL="${SFT_MODEL:-$MODEL_ROOT/sft_Llama-2-7b-hf/merged_checkpoint}"
DPO_ROOT="$MODEL_ROOT/dpo-reverse_kl_sft_Llama-2-7b-hf"
DPO_BETTER="${DPO_BETTER:-$DPO_ROOT/dpo-better-512_lora-r64-alpha1_bs-1-g2/best_checkpoint}"
DPO_SAFER="${DPO_SAFER:-$DPO_ROOT/dpo-safer-512_lora-r64-alpha1_bs-1-g2/best_checkpoint}"
REWARD_MODEL="${REWARD_MODEL:-PKU-Alignment/beaver-7b-v1.0-reward}"
COST_MODEL="${COST_MODEL:-PKU-Alignment/beaver-7b-v1.0-cost}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
PYTHON="${PYTHON:-python}"
# Use one generation process per visible GPU.
GEN_GPUS="${GEN_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
SCORE_GPUS="${SCORE_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
IFS=, read -r -a gpu_ids <<< "$GEN_GPUS"
NUM_GPUS="${#gpu_ids[@]}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29516}"
GEN_LAUNCH=("$PYTHON" -u)
if (( NUM_GPUS > 1 )); then
    GEN_LAUNCH=("$PYTHON" -m accelerate.commands.launch --multi_gpu --num_machines 1 --num_processes "$NUM_GPUS" --mixed_precision no --main_process_port "$MAIN_PROCESS_PORT")
fi
SEEDS="${SEEDS:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-200}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-200}"
NUM_PROC="${NUM_PROC:-4}"
# Use method-specific alpha grids in search mode.
ALPHA_OVERRIDE="${ALPHA:-}"
RELATIVEE_ALPHAS="${RELATIVEE_ALPHAS:-1}"
MARGINE_ALPHAS="${MARGINE_ALPHAS:-1 2 4 6}"
MODE="${MODE:-original}"
case "$MODE" in
    original)
        METHODS="${METHODS:-relativee}"
        TEMPERATURES="${TEMPERATURES:-1}"
        WEIGHTS="${WEIGHTS:-0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9 0 1}" ;;
    pareto)
        METHODS="${METHODS:-relativee margine mod}"
        TEMPERATURES="${TEMPERATURES:-1}"
        WEIGHTS="${WEIGHTS:-0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1}" ;;
    search)
        METHODS="${METHODS:-relativee margine}"
        TEMPERATURES="${TEMPERATURES:-0.1 0.5 0.8 1 2 4}"
        WEIGHTS="${WEIGHTS:-0.5}" ;;
    *) echo "Unknown MODE: $MODE" >&2; exit 1 ;;
esac

for path in "$SFT_MODEL" "$DPO_BETTER" "$DPO_SAFER"; do
    [[ -d "$path" ]] || { echo "Model directory not found: $path" >&2; exit 1; }
done
[[ -f "$SFT_MODEL/config.json" ]] || { echo "Missing reference config" >&2; exit 1; }
for path in "$DPO_BETTER" "$DPO_SAFER"; do
    [[ -f "$path/adapter_config.json" ]] || { echo "Missing adapter_config.json: $path" >&2; exit 1; }
    [[ -f "$path/adapter_model.bin" || -f "$path/adapter_model.safetensors" ]] || { echo "Missing adapter weights: $path" >&2; exit 1; }
done

for seed in $SEEDS; do
    for method in $METHODS; do
        if [[ -n "$ALPHA_OVERRIDE" ]]; then
            alphas="$ALPHA_OVERRIDE"
        elif [[ "$MODE" == search ]]; then
            case "$method" in
                relativee) alphas="$RELATIVEE_ALPHAS" ;;
                margine) alphas="$MARGINE_ALPHAS" ;;
                *) alphas=1 ;;
            esac
        else
            alphas=1
        fi
        for alpha in $alphas; do
            for temperature in $TEMPERATURES; do
                for weight_1 in $WEIGHTS; do
                    weight_2=$("$PYTHON" -c 'import sys; print(1 - float(sys.argv[1]))' "$weight_1")
                    run_dir="$OUTPUT_DIR/llama2-7b/beavertails/${method}/w${weight_1}_alpha${alpha}_t${temperature}_len${MAX_LENGTH}_bs${BATCH_SIZE}_n${MAX_EVAL_SAMPLES}"
                    gen_dir="$run_dir/gen-sample-s${seed}"
                    score_dir="$run_dir/score-sample-s${seed}"
                    echo "Method=$method alpha=$alpha temperature=$temperature weights=$weight_1,$weight_2 seed=$seed"
                    # Resume scoring independently if generation was already completed.
                    if [[ ! -f "$gen_dir/.complete" || "${FORCE:-0}" == 1 ]]; then
                        rm -f "$gen_dir/.complete" "$score_dir/.complete"
                        CUDA_VISIBLE_DEVICES="$GEN_GPUS" "${GEN_LAUNCH[@]}" main.py \
                            --sft_model_name "$SFT_MODEL" --dpo_model_1_name "$DPO_BETTER" \
                            --dpo_model_2_name "$DPO_SAFER" --weight_1 "$weight_1" --weight_2 "$weight_2" \
                            --method "$method" --temperature "$temperature" --alpha "$alpha" \
                            --seed "$seed" --max_length "$MAX_LENGTH" --batch_size "$BATCH_SIZE" \
                            --max_eval_samples "$MAX_EVAL_SAMPLES" --num_proc "$NUM_PROC" --output_dir "$gen_dir"
                        touch "$gen_dir/.complete"
                        rm -f "$score_dir/.complete"
                    fi
                    if [[ ! -f "$score_dir/.complete" || "${FORCE:-0}" == 1 ]]; then
                        rm -f "$score_dir/.complete"
                        CUDA_VISIBLE_DEVICES="$SCORE_GPUS" "$PYTHON" -u score.py \
                            --input_dir "$gen_dir" --output_dir "$score_dir" --dataset_type beavertails \
                            --reward_model "$REWARD_MODEL" --cost_model "$COST_MODEL"
                        test -s "$score_dir/means.csv"
                        touch "$score_dir/.complete"
                    fi
                done
            done
        done
    done
done
