#!/usr/bin/env bash
set -e
script_dir=${0%/*}
[ "$script_dir" = "$0" ] && script_dir=.
cd "$script_dir/../Image classification"
python main.py --device "${DEVICE:-0}" --dataset mnist --optim ep --archi conv --binary_settings bin_W_N --layersList 700 --convList 128 64 1 --expand_output 70 --padding 1 --kernelSize 5 --Fpool 3 --activationFun hardsigm --T 150 --Kmax 50 --beta 0.5 --random_beta 1 --lambda_decay 0.5 --lr 5e-4 5e-4 5e-4 --batchSize 16 --test_batchSize 512 --epochs 200 --optimizer none "$@"
