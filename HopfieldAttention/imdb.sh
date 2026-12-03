# python main.py --device 0 --dataset imdb --optim ep --archi att --binary_settings bin_crn \
#     --layersList 300 300 200 --expand_output 100 --activationFun hardsigm --T 250 --Kmax 50 \
#     --beta 0.5 --random_beta 0 --lambda_decay 0.7 --lr 1e-5 1e-5 1e-5 1e-5 --batchSize 10 \
#     --test_batchSize 20 --epochs 200 --optimizer adamw --lr-decay --seq_len 256

python main.py --device 0 --dataset imdb --optim ep --archi att --binary_settings bin_crn \
    --layersList 300 300 200 --expand_output 100 --activationFun hardsigm --T 150 --Kmax 50 \
    --beta 0.5 --random_beta 0 --lambda_decay 0.5 --lr 1e-5 1e-5 1e-5 1e-5 --batchSize 64 \
    --test_batchSize 1 --epochs 200 --optimizer adamw --lr-decay --seq_len 256

