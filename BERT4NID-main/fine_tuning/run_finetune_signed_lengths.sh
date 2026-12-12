#!/usr/bin/env bash
set -e -o pipefail

if (( $# < 2 )); then
    printf 'Usage: %s DATASET DATA_DIR [training options]\n' "$0" >&2
    exit 2
fi

dataset=$1
data_dir=$(realpath -- "$2")
shift 2

if [[ ! "$dataset" =~ ^[[:alnum:]_][[:alnum:]_-]*$ ]]; then
    printf 'Invalid dataset name: %s\n' "$dataset" >&2
    exit 2
fi

for split in train val test; do
    if [[ ! -f "$data_dir/$split.tsv" ]]; then
        printf 'Missing dataset file: %s\n' "$data_dir/$split.tsv" >&2
        exit 2
    fi
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run_id=$(date '+%Y-%m-%d_%H-%M-%S')
log_root=fine_tuning/logs/signed_lengths
log_dir="$log_root/$run_id"
log_file="$log_dir/$dataset.log"
mkdir -p "$log_root"
mkdir "$log_dir"

{
    printf '数据集: %s\n日志文件: %s\n' "$dataset" "$PWD/$log_file"
    python -u fine_tuning/finetune_signed_lengths.py "$@" \
        --train_path "$data_dir/train.tsv" \
        --val_path "$data_dir/val.tsv" \
        --test_path "$data_dir/test.tsv" \
        --output_dir "$log_dir"
} 2>&1 | tee "$log_file"
