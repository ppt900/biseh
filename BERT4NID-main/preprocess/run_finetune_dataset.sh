#!/usr/bin/env bash

log_file="datasets/finetune_dataset_time.log"

# python preprocess/finetune_dataset.py --dataset ustc \
#     --split_session_folder /data/datasets_lzy/processed_datasets/ustc/split_sessions/ \
#     --level flow --output_path datasets/finetune_dataset.tsv


start=$(date +%s)
python preprocess/finetune_dataset.py --dataset med \
    --split_session_folder /data/datasets_lzy/processed_datasets/med/split_sessions/ \
    --level flow --output_path datasets/finetune_dataset_med.tsv
end=$(date +%s)
elapsed=$((end - start))
printf '[%s] med 耗时：%02d小时%02d分%02d秒\n' "$(date '+%F %T')" "$((elapsed / 3600))" "$((elapsed % 3600 / 60))" "$((elapsed % 60))" >> "$log_file"


start=$(date +%s)
python preprocess/finetune_dataset.py --dataset mqtt \
    --split_session_folder /data/datasets_lzy/processed_datasets/mqtt/split_sessions/ \
    --level flow --output_path datasets/finetune_dataset_mqtt.tsv
end=$(date +%s)
elapsed=$((end - start))
printf '[%s] mqtt 耗时：%02d小时%02d分%02d秒\n' "$(date '+%F %T')" "$((elapsed / 3600))" "$((elapsed % 3600 / 60))" "$((elapsed % 60))" >> "$log_file"

start=$(date +%s)
python preprocess/finetune_dataset.py --dataset kitsune \
    --split_session_folder /data/datasets_lzy/processed_datasets/kitsune/split_sessions/ \
    --level flow --output_path datasets/finetune_dataset_kitsune.tsv
end=$(date +%s)
elapsed=$((end - start))
printf '[%s] kitsune 耗时：%02d小时%02d分%02d秒\n' "$(date '+%F %T')" "$((elapsed / 3600))" "$((elapsed % 3600 / 60))" "$((elapsed % 60))" >> "$log_file"
