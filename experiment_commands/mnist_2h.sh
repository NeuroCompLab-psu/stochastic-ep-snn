#!/usr/bin/env bash
set -e
script_dir=${0%/*}
[ "$script_dir" = "$0" ] && script_dir=.
cd "$script_dir/../Image classification"
python main.py --device "${DEVICE:-0}" --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 512 512 700 --expand_output 70 --activationFun hardsigm --T 60 --Kmax 15 --beta 0.5 --random_beta 1 --lambda_decay 0.5 --lr 2e-2 2e-2 3.5e-1 --batchSize 64 --test_batchSize 512 --epochs 200 --lr-decay --optimizer none "$@"
