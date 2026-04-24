#!/bin/bash
# Run all baseline comparisons on Split-CIFAR100

SEEDS="42 123 456"
OUTPUT_DIR="results"

for SEED in $SEEDS; do
    echo "============================================"
    echo "Running with seed=$SEED"
    echo "============================================"

    # Fine-tuning (lower bound)
    python main.py --config configs/finetune_cifar100.yaml --seed $SEED --output_dir $OUTPUT_DIR

    # EWC
    python main.py --config configs/ewc_cifar100.yaml --seed $SEED --output_dir $OUTPUT_DIR

    # BioReg (ours)
    python main.py --config configs/bioreg_cifar100.yaml --seed $SEED --output_dir $OUTPUT_DIR
done

echo "All experiments complete."
