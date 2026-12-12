#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s DATASET_DIR RUN_DIR\n' "$0" >&2
    exit 2
fi

dataset_dir=$(realpath -- "$1")
run_dir=$(realpath -m -- "$2")
python_bin=${STTRACK_PYTHON:-/home/gth/anaconda3/envs/STTrack/bin/python}
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for file in dataset.pt vocab.txt summary.json; do
    if [[ ! -s "$dataset_dir/$file" ]]; then
        printf 'Missing dataset file: %s\n' "$dataset_dir/$file" >&2
        exit 1
    fi
done
mkdir -p "$run_dir/checkpoints"
if [[ -e "$run_dir/pretrain.log" ]] || compgen -G "$run_dir/checkpoints/length_bert.bin-*" >/dev/null; then
    printf 'Run already exists: %s\n' "$run_dir" >&2
    exit 1
fi

exec > "$run_dir/pretrain.log" 2>&1
status_report() {
    status=$?
    printf '\nFinished: %s (exit %d)\n' "$(date -Iseconds)" "$status"
    printf 'Run total time: %02d:%02d:%02d\n' "$((SECONDS / 3600))" "$((SECONDS / 60 % 60))" "$((SECONDS % 60))"
}
SECONDS=0
trap status_report EXIT
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
printf 'Started: %s\nDataset: %s\nPython: %s\n' "$(date -Iseconds)" "$dataset_dir" "$python_bin"
printf 'BERT4NID Medium | dynamic MLM | 200000 steps | global batch size 128 | input length 128 | seed 3407\n'
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 2, "Expected two CUDA devices"; print("CUDA devices:", ", ".join(torch.cuda.get_device_name(i) for i in range(2)))'

"$python_bin" -B -u pre_training/pretrain.py \
    --dataset_path "$dataset_dir/dataset.pt" \
    --vocab_path "$dataset_dir/vocab.txt" \
    --output_model_path "$run_dir/checkpoints/length_bert.bin" \
    --config_path configs/bert/medium_config.json \
    --target mlm --tokenizer space --embedding word_pos_seg --encoder transformer --mask fully_visible \
    --world_size 2 --gpu_ranks 0 1 --batch_size 64 --seed 3407 \
    --total_steps 200000 --save_checkpoint_steps 10000 --report_steps 100 \
    --optimizer adamw --scheduler linear --warmup 0.1 --learning_rate 2e-5

test -s "$run_dir/checkpoints/length_bert.bin-200000"
