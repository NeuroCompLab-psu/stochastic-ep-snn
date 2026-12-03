#!/usr/bin/env bash
set -e
script_dir=${0%/*}
[ "$script_dir" = "$0" ] && script_dir=.
cd "$script_dir/../Image classification"
python main.py --device "${DEVICE:-0}" --dataset cifar10 --optim ep --archi conv --binary_settings bin_crn --layersList 500 --convList 256 256 128 64 3 --expand_output 50 --padding 2 --kernelSize 5 --Fpool 2 --activationFun hardsigm --T 250 --Kmax 50 --beta 0.15 --random_beta 0 --lambda_decay 0.3 --lr 1e-4 1e-4 1e-4 1e-4 1e-4 --batchSize 100 --test_batchSize 256 --epochs 200 --third_phase --optimizer adamw --lr-decay "$@"
