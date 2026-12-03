#!/usr/bin/env bash
set -e
script_dir=${0%/*}
[ "$script_dir" = "$0" ] && script_dir=.
cd "$script_dir/../Image classification"
python main.py --device "${DEVICE:-0}" --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 512 100 --expand_output 10 --activationFun hardsigm --T 60 --Kmax 15 --beta 0.75 --random_beta 1 --lambda_decay 0.5 --lr 3e-3 3e-3 --batchSize 4 --test_batchSize 512 --epochs 100 "$@"
