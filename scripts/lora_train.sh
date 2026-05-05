#!/bin/bash

echo "======================================"
echo "Starting LORA Training"
echo "======================================"

START_TIME=$(date +%s)
START_READABLE=$(date "+%Y-%m-%d %H:%M:%S")

echo "Start Time: $START_READABLE"
echo ""

CUDA_VISIBLE_DEVICES="2" python3 lora_clean.py \
    --output_dir adapter/output/path \
    --train_dataset_path train/dataset/path \
    --eval_dataset_path eval/dataset/path

END_TIME=$(date +%s)
END_READABLE=$(date "+%Y-%m-%d %H:%M:%S")

TOTAL_TIME=$((END_TIME - START_TIME))

HOURS=$((TOTAL_TIME / 3600))
MINUTES=$(((TOTAL_TIME % 3600) / 60))
SECONDS=$((TOTAL_TIME % 60))

echo ""
echo "======================================"
echo "End Time: $END_READABLE"
echo "Total Time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "======================================"