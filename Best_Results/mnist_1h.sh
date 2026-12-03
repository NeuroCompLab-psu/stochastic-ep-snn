

python main.py --device 0 --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 512 100 --expand_output 10 --activationFun hardsigm --T 60 --Kmax 15 --beta 0.75 --random_beta 1 --lambda_decay 0.5 --lr 3e-3 3e-3 --batchSize 4 --test_batchSize 512 --epochs 100 | tee linear_1h_o10_b0.75_d0.5_6015_bs4_lr3e-3
