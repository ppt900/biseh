#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
PRETRAINED_MODEL="${PRETRAINED_MODEL:-checkpoints/pretrained_bert.bin-500000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EPOCHS="${EPOCHS:-10}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
ADAPTER_SIZE="${ADAPTER_SIZE:-64}"
ADAPTER_SCALE="${ADAPTER_SCALE:-1.0}"
RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="few_shot/logs/mqtt_comparison/$RUN_ID"
SUMMARY_FILE="$LOG_DIR/results.txt"

for file in "$PRETRAINED_MODEL" vocab/vocab.txt configs/bert/medium_config.json \
    datasets/finetune_dataset_mqtt_{train,val,test}.tsv; do
    if [[ ! -f "$file" ]]; then
        printf '缺少输入文件: %s\n' "$file" >&2
        exit 1
    fi
done

mkdir -p "$LOG_DIR" checkpoints
printf 'MQTT few-shot 对比（每组运行一次，种子 0）\n预训练权重: %s\nBatch size: %s | epochs: %s | learning rate: %s\nAdapter size: %s | scale: %s\n' \
    "$PRETRAINED_MODEL" "$BATCH_SIZE" "$EPOCHS" "$LEARNING_RATE" "$ADAPTER_SIZE" "$ADAPTER_SCALE" > "$SUMMARY_FILE"

for n_shots in 0.1 0.01; do
    for method in full adapter; do
        log_file="$LOG_DIR/${method}_${n_shots}.log"
        model_file="checkpoints/fewshot_mqtt_${method}_${n_shots}_${RUN_ID}.bin"
        adapter_args=()
        if [[ "$method" == adapter ]]; then
            adapter_args=(--use_adapter --adapter_size "$ADAPTER_SIZE" --adapter_scale "$ADAPTER_SCALE")
        fi

        printf '\n开始实验: n_shots=%s, method=%s\n' "$n_shots" "$method"
        "$PYTHON" -u few_shot/few_shot.py \
            --pretrained_model_path "$PRETRAINED_MODEL" \
            --vocab_path vocab/vocab.txt \
            --train_path datasets/finetune_dataset_mqtt_train.tsv \
            --val_path datasets/finetune_dataset_mqtt_val.tsv \
            --test_path datasets/finetune_dataset_mqtt_test.tsv \
            --config_path configs/bert/medium_config.json \
            --epochs_num "$EPOCHS" --batch_size "$BATCH_SIZE" \
            --embedding word_pos_seg --encoder transformer --mask fully_visible \
            --seq_length 128 --learning_rate "$LEARNING_RATE" \
            --output_model_path "$model_file" --n_shots "$n_shots" \
            "${adapter_args[@]}" 2>&1 | tee "$log_file"

        test_results=$(awk '
            /Test set evaluation\./ {in_test=1; next}
            in_test && /^Acc\. \(Correct\/Total\):/ {accuracy=$0; next}
            in_test && /^Precision: .*Recall: .*F1-score:/ {metrics=$0}
            END {if (accuracy == "" || metrics == "") exit 1; print accuracy; print metrics}
        ' "$log_file") || { printf '未找到完整测试结果: %s\n' "$log_file" >&2; exit 1; }
        printf '\nn_shots: %s | method: %s\n%s\n' \
            "$n_shots" "$method" "$test_results" >> "$SUMMARY_FILE"
    done
done

printf '\n实验汇总: %s\n' "$SUMMARY_FILE"
cat "$SUMMARY_FILE"
