python main.py --device 6 --dataset cifar10 --optim ep --archi conv --binary_settings bin_crn --layersList 500 \
    --convList 256 256 128 64 3 --expand_output 50 --padding 2 --kernelSize 5 --Fpool 2 --activationFun hardsigm \
    --T 250 --Kmax 50 --beta 0.15 --random_beta 0 --lambda_decay 0.3 --lr 1e-4 1e-4 1e-4 1e-4 1e-4 --batchSize 100 \
    --test_batchSize 256 --epochs 200 --third_phase --optimizer adamw --lr-decay --spike_dist poisson 
    
python main.py --device 6 --dataset cifar10 --optim ep --archi conv --binary_settings bin_crn --layersList 500 \
    --convList 256 256 128 64 3 --expand_output 50 --padding 2 --kernelSize 5 --Fpool 2 --activationFun hardsigm \
    --T 250 --Kmax 50 --beta 0.15 --random_beta 0 --lambda_decay 0.3 --lr 1e-4 1e-4 1e-4 1e-4 1e-4 --batchSize 100 \
    --test_batchSize 256 --epochs 200 --third_phase --optimizer adamw --lr-decay --spike_dist bernoulli 