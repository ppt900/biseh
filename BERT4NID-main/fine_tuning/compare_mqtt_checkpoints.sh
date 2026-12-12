#!/usr/bin/env bash

# 从项目根目录运行，确保数据和模型路径正确。
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
batch_size=128
LOG_DIR="fine_tuning/logs/mqtt_checkpoints/$RUN_ID"
mkdir -p "$LOG_DIR" || exit 1
SUMMARY_FILE="$LOG_DIR/results.txt"
printf 'MQTT checkpoint 对比测试集结果\nbatch size: %s | epochs: 20 | learning rate: 2e-5\n' "$batch_size" > "$SUMMARY_FILE" || exit 1

for step in 480000 460000 450000 230000; do
  LOG_FILE="$LOG_DIR/checkpoint${step}.log"
  MODEL_FILE="checkpoints/mqtt_checkpoint${step}_batch${batch_size}_${RUN_ID}.bin"
  {
    start_seconds=$(date +%s)
    printf '\n预训练 checkpoint: %s\n' "$step"
    printf '开始时间: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    printf '日志文件: %s\n模型文件: %s\n' "$LOG_FILE" "$MODEL_FILE"

    python -u fine_tuning/finetune.py \
        --pretrained_model_path "checkpoints/pretrained_bert.bin-${step}" \
        --vocab_path vocab/vocab.txt \
        --train_path datasets/finetune_dataset_mqtt_train.tsv \
        --val_path datasets/finetune_dataset_mqtt_val.tsv \
        --test_path datasets/finetune_dataset_mqtt_test.tsv \
        --config_path configs/bert/medium_config.json \
        --epochs_num 20 \
        --batch_size "$batch_size" \
        --embedding word_pos_seg \
        --encoder transformer \
        --mask fully_visible \
        --seq_length 128 \
        --learning_rate 2e-5 \
        --output_model_path "$MODEL_FILE"
    train_status=$?

    end_seconds=$(date +%s)
    elapsed=$((end_seconds - start_seconds))
    printf '\n结束时间: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    printf '总耗时: %d小时 %d分钟 %d秒\n' "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
    printf '训练退出码: %d\n' "$train_status"
    exit "$train_status"
  } 2>&1 | tee "$LOG_FILE"

  train_status=${PIPESTATUS[0]}
  if [ "$train_status" -ne 0 ]; then
    echo "checkpoint $step 训练失败，停止后续实验。"
    exit "$train_status"
  fi
  test_results=$(awk '
    /Test set evaluation\./ {in_test=1; next}
    in_test && /^Acc\. \(Correct\/Total\):/ {accuracy=$3; correct_total=$4; got_accuracy=1; next}
    in_test && /^Precision: .*Recall: .*F1-score:/ {
      gsub(/,/, "", $2); gsub(/,/, "", $4)
      printf "Accuracy: %s, Precision: %s, Recall: %s, F1-score: %s, Correct/Total: %s\n", accuracy, $2, $4, $6, correct_total
      metrics=1; in_test=0
    }
    END {if (!got_accuracy || !metrics) exit 1}
  ' "$LOG_FILE")
  if [ "$?" -ne 0 ]; then
    echo "未能从 $LOG_FILE 中找到完整的测试集结果。"
    exit 1
  fi
  printf '\n预训练 checkpoint: %s\n%s\n' "$step" "$test_results" >> "$SUMMARY_FILE" || exit 1
done

printf '\n全部测试集结果（%s）：\n' "$SUMMARY_FILE"
cat "$SUMMARY_FILE"
