# Stochastic Equilibrium Propagation for Spiking Neural Networks

The project contains the following files:

+ `main.py`: includes all the parameter definitions and initializes networks as well as optimizers

+ `Network.py`: includes the network topologies.

+ `Tools.py`: contains training and testing functions

## Package requirements

The following libraries are required
```
pytorch
torchvision
scipy
tonic
tqdm
```
## Start to run

1H MNIST
```bash
python main.py --device 0 --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 512 100 --expand_output 10 --activationFun hardsigm --T 60 --Kmax 15 --beta 0.75 --random_beta 1 --lambda_decay 0.5 --lr 3e-3 3e-3 --batchSize 4 --test_batchSize 512 --epochs 100 --optimizer none
```
2H MNIST
```bash
python main.py --device 2 --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 512 512 700 --expand_output 70 --activationFun hardsigm --T 60 --Kmax 15 --beta 0.5 --random_beta 1 --lambda_decay 0.5 --lr 2e-2 2e-2 3.5e-1 --batchSize 64 --test_batchSize 512 --epochs 200 --lr-decay --optimizer none
```
CONV MNIST
```bash
python main.py --device 0 --dataset mnist --optim ep --archi conv --binary_settings bin_crn --layersList 700 --convList 128 64 1 --expand_output 70 --padding 1 --kernelSize 5 --Fpool 3 --activationFun hardsigm --T 150 --Kmax 50 --beta 0.5 --random_beta 1 --lambda_decay 0.5 --lr 5e-4 5e-4 5e-4 --batchSize 16 --test_batchSize 512 --epochs 200 --optimizer adamw 
```
CONV CIFAR-10
```bash
python main.py --device 2 --dataset cifar10 --optim ep --archi conv --binary_settings bin_crn --layersList 500 --convList 256 256 128 64 3 --expand_output 50 --padding 2 --kernelSize 5 --Fpool 2 --activationFun hardsigm --T 250 --Kmax 50 --beta 0.15 --random_beta 0 --lambda_decay 0.3 --lr 1e-4 1e-4 1e-4 1e-4 1e-4 --batchSize 100 --test_batchSize 256 --epochs 200 --third_phase --optimizer adamw --lr-decay 
```
CONV DVS Gesture
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --device 4 --dataset dvsgesture --optim ep --archi conv --binary_settings bin_crn --layersList 550 --convList 256 128 64 2 --expand_output 50 --padding 1 --kernelSize 5 --Fpool 2 --activationFun hardsigm --T 150 --Kmax 35 --beta 0.25 --random_beta 0 --lambda_decay 0.25 --lr 1e-4 1e-4 1e-4 1e-4 --batchSize 64 --test_batchSize 256 --epochs 200 --optimizer adamw --lr-decay --third_phase
```