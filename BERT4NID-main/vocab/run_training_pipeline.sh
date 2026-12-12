#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ -d "$script_dir/pre_training" ]]; then
    project_dir="$script_dir"
else
    project_dir="$(cd "$script_dir/.." && pwd)"
fi

# 修改这里的路径或参数以配置实验。
corpus_path="${CORPUS_PATH:-$project_dir/vocab/corpora_without_normal.txt}"
vocab_path="${VOCAB_PATH:-$project_dir/vocab/vocab_without_normal.txt}"
dataset_path="$project_dir/datasets/pretrained_bert_dataset_without_normal.pt"
processes_num=8
total_steps=500000
save_checkpoint_steps=10000
batch_size=64
finetune_batch_size=128
finetune_epochs=20

for dataset in ustc med mqtt kitsune; do
    for split in train val test; do
        path="$project_dir/datasets/finetune_dataset_${dataset}_${split}.tsv"
        [[ -f "$path" ]] || { echo "微调数据不存在: $path" >&2; exit 1; }
    done
done

[[ -f "$corpus_path" ]] || { echo "语料不存在: $corpus_path" >&2; exit 1; }
[[ -f "$vocab_path" ]] || { echo "词表不存在: $vocab_path" >&2; exit 1; }
[[ ! -e "$dataset_path" ]] || { echo "数据集已存在，不会覆盖: $dataset_path" >&2; exit 1; }
corpus_path="$(realpath "$corpus_path")"
vocab_path="$(realpath "$vocab_path")"

mkdir -p "$project_dir/vocab/pretrain_runs"
run_dir="$(mktemp -d "$project_dir/vocab/pretrain_runs/$(date '+%Y%m%d_%H%M%S')_XXXXXX")"
echo "实验目录: $run_dir"
echo "日志文件: $run_dir/pretrain.log"
exec > "$run_dir/pretrain.log" 2>&1
export PYTHONUNBUFFERED=1
trap 'status=$?; echo "失败: $(date "+%Y-%m-%d %H:%M:%S %Z")，退出状态: $status"' ERR

echo "开始: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "语料: $corpus_path"
echo "词表: $vocab_path"
mkdir -p "$run_dir/checkpoints"
cd "$run_dir"

echo "开始生成数据集: $(date '+%Y-%m-%d %H:%M:%S %Z')"
python -u "$project_dir/preprocess/pretrain_dataset.py" \
    --corpus_path "$corpus_path" \
    --vocab_path "$vocab_path" \
    --dataset_path "$dataset_path" \
    --processes_num "$processes_num" --target bert
[[ -s "$dataset_path" ]] || { echo "数据集为空或不存在" >&2; exit 1; }
echo "数据集生成结束: $(date '+%Y-%m-%d %H:%M:%S %Z')"

echo "开始预训练: $(date '+%Y-%m-%d %H:%M:%S %Z')"
python -u "$project_dir/pre_training/pretrain.py" \
    --dataset_path "$dataset_path" \
    --vocab_path "$vocab_path" \
    --output_model_path "$run_dir/checkpoints/pretrained_bert_without_normal.bin" \
    --config_path "$project_dir/configs/bert/medium_config.json" \
    --total_steps "$total_steps" --save_checkpoint_steps "$save_checkpoint_steps" \
    --batch_size "$batch_size" --embedding word_pos_seg \
    --encoder transformer --mask fully_visible --target bert \
    --world_size 2 --gpu_ranks 0 1
echo "预训练结束: $(date '+%Y-%m-%d %H:%M:%S %Z')"

pretrained_model="$run_dir/checkpoints/pretrained_bert_without_normal.bin-$total_steps"
[[ -s "$pretrained_model" ]] || { echo "预训练模型不存在: $pretrained_model" >&2; exit 1; }
for dataset in ustc med mqtt kitsune; do
    echo "开始微调 $dataset: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    python -u "$project_dir/fine_tuning/finetune.py" \
        --pretrained_model_path "$pretrained_model" \
        --vocab_path "$vocab_path" \
        --train_path "$project_dir/datasets/finetune_dataset_${dataset}_train.tsv" \
        --val_path "$project_dir/datasets/finetune_dataset_${dataset}_val.tsv" \
        --test_path "$project_dir/datasets/finetune_dataset_${dataset}_test.tsv" \
        --config_path "$project_dir/configs/bert/medium_config.json" \
        --epochs_num "$finetune_epochs" --batch_size "$finetune_batch_size" \
        --embedding word_pos_seg --encoder transformer --mask fully_visible \
        --seq_length 128 --learning_rate 2e-5 \
        --output_model_path "$run_dir/checkpoints/finetune_${dataset}_without_normal.bin" \
        > "$run_dir/finetune_${dataset}.log" 2>&1
    echo "微调 $dataset 结束: $(date '+%Y-%m-%d %H:%M:%S %Z')；日志: $run_dir/finetune_${dataset}.log"
done
