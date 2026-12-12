#!/usr/bin/env bash

cd "$(dirname "$0")/.." || exit 1

export PYTHONUNBUFFERED=1

{
echo "预训练开始: $(date '+%Y-%m-%d %H:%M:%S %Z')"

python -u pre_training/pretrain.py \
    --dataset_path datasets/pretrained_bert_dataset.pt \
    --vocab_path vocab/vocab.txt \
    --output_model_path checkpoints/pretrained_bert.bin \
    --total_steps 500000 \
    --save_checkpoint_steps 10000 \
    --batch_size 64 \
    --embedding word_pos_seg \
    --encoder transformer \
    --mask fully_visible \
    --target bert
status=$?

echo "预训练结束: $(date '+%Y-%m-%d %H:%M:%S %Z') (退出状态: $status)"
exit "$status"
} > pretrain.log 2>&1
