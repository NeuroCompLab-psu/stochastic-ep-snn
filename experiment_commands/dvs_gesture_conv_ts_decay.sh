#!/usr/bin/env bash
set -e
script_dir=${0%/*}
[ "$script_dir" = "$0" ] && script_dir=.
cd "$script_dir/../DVS_gesture"
python main.py --device "${DEVICE:-0}" --dataset dvsgesture --optim ep --archi conv --binary_settings bin_crn \
    --layersList 550 --convList 256 128 64 2 --expand_output 50 --padding 1 --kernelSize 5 \
    --Fpool 2 --activationFun hardsigm --T 150 --Kmax 35 --beta 0.25 --random_beta 0 \
    --lambda_decay 0.25 --lr 1e-4 1e-4 1e-4 1e-4 --batchSize 64 --test_batchSize 256 \
    --epochs 100 --optimizer adamw --lr-decay --third_phase --ts_decay 0.3 "$@"
