#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
PRETRAINED_MODEL="${PRETRAINED_MODEL:-checkpoints/pretrained_bert.bin-500000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
ADAPTER_SIZE="${ADAPTER_SIZE:-64}"
ADAPTER_SCALE="${ADAPTER_SCALE:-1.0}"
RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="few_shot/logs/kitsune_adapter_sweep/$RUN_ID"
SUMMARY_FILE="$LOG_DIR/results.txt"

for file in "$PRETRAINED_MODEL" vocab/vocab.txt configs/bert/medium_config.json \
    datasets/finetune_dataset_kitsune_{train,val,test}.tsv; do
    if [[ ! -f "$file" ]]; then
        printf '缺少输入文件: %s\n' "$file" >&2
        exit 1
    fi
done

mkdir -p "$LOG_DIR" checkpoints
printf 'Kitsune 1%% 数据 Full 与 Adapter 对比（每组运行一次，种子 0）\n预训练权重: %s\nBatch size: %s | Adapter size: %s | scale: %s\n每组按验证集准确率选择 epoch；组间按测试集准确率比较。\n' \
    "$PRETRAINED_MODEL" "$BATCH_SIZE" "$ADAPTER_SIZE" "$ADAPTER_SCALE" > "$SUMMARY_FILE"

n_shots=0.01
total_start=$SECONDS
timings=()
printf '\n%-7s %-10s %-9s %8s %10s %8s %8s %12s\n' \
    'Epoch' 'LR' 'Method' 'Accuracy' 'Precision' 'Recall' 'F1' 'Delta(Acc)' >> "$SUMMARY_FILE"
for epochs in 10 20; do
    for learning_rate in 5e-6 2e-5 1e-4; do
        for method in full adapter; do
            name="${method}_shot${n_shots}_epoch${epochs}_lr${learning_rate}"
            log_file="$LOG_DIR/$name.log"
            model_file="checkpoints/kitsune_${name}_${RUN_ID}.bin"
            adapter_args=()
            if [[ "$method" == adapter ]]; then
                adapter_args=(--use_adapter --adapter_size "$ADAPTER_SIZE" --adapter_scale "$ADAPTER_SCALE")
            fi
            printf '\n开始实验: method=%s | n_shots=%s | epochs=%s | learning_rate=%s\n' "$method" "$n_shots" "$epochs" "$learning_rate"
            run_start=$SECONDS
            "$PYTHON" -u few_shot/few_shot.py \
                --pretrained_model_path "$PRETRAINED_MODEL" \
                --vocab_path vocab/vocab.txt \
                --train_path datasets/finetune_dataset_kitsune_train.tsv \
                --val_path datasets/finetune_dataset_kitsune_val.tsv \
                --test_path datasets/finetune_dataset_kitsune_test.tsv \
                --config_path configs/bert/medium_config.json \
                --epochs_num "$epochs" --batch_size "$BATCH_SIZE" \
                --embedding word_pos_seg --encoder transformer --mask fully_visible \
                --seq_length 128 --learning_rate "$learning_rate" \
                --output_model_path "$model_file" --n_shots "$n_shots" \
                "${adapter_args[@]}" 2>&1 | tee "$log_file"
            elapsed=$((SECONDS - run_start))

            test_results=$(awk '
                /Test set evaluation\./ {in_test=1; next}
                in_test && /^Acc\. \(Correct\/Total\):/ {accuracy=$3; next}
                in_test && /^Precision: .*Recall: .*F1-score:/ {
                    gsub(/,/, "", $2); gsub(/,/, "", $4)
                    precision=$2; recall=$4; f1=$6
                }
                END {if (accuracy == "" || precision == "" || recall == "" || f1 == "") exit 1;
                     print accuracy, precision, recall, f1}
            ' "$log_file") || { printf '未找到完整测试结果: %s\n' "$log_file" >&2; exit 1; }
            read -r accuracy precision recall f1 <<< "$test_results"
            if [[ "$method" == full ]]; then
                full_accuracy="$accuracy"
                full_results=("$accuracy" "$precision" "$recall" "$f1")
            else
                adapter_accuracy="$accuracy"
                adapter_results=("$accuracy" "$precision" "$recall" "$f1")
            fi
            printf -v timing '  Epoch=%-2s LR=%-5s %-7s %d分%02d秒' \
                "$epochs" "$learning_rate" "$method" "$((elapsed / 60))" "$((elapsed % 60))"
            timings+=("$timing")
        done
        delta=$(awk -v adapter="$adapter_accuracy" -v full="$full_accuracy" \
            'BEGIN {printf "%+.4f", adapter - full}')
        printf '\n%-7s %-10s %-9s %8s %10s %8s %8s %12s\n' \
            "$epochs" "$learning_rate" 'Full' "${full_results[@]}" '-' >> "$SUMMARY_FILE"
        printf '%-7s %-10s %-9s %8s %10s %8s %8s %12s\n' \
            '' '' 'Adapter' "${adapter_results[@]}" "$delta" >> "$SUMMARY_FILE"
    done
done

total_elapsed=$((SECONDS - total_start))
printf '\n耗时统计：\n' >> "$SUMMARY_FILE"
printf '%s\n' "${timings[@]}" >> "$SUMMARY_FILE"
printf '\n总耗时: %d小时%d分%02d秒\n' "$((total_elapsed / 3600))" \
    "$(((total_elapsed % 3600) / 60))" "$((total_elapsed % 60))" >> "$SUMMARY_FILE"
printf '\n实验汇总: %s\n' "$SUMMARY_FILE"
cat "$SUMMARY_FILE"
