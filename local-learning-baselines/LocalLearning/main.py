# -*- coding: utf-8 -*-

import sys
import argparse
import train
import setup
import os
import random
import numpy as np
import torch
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def main(epochs=100, lr=1e-4, batch_size=100):
    parser = argparse.ArgumentParser(description='Training fully-connected and convolutional networks using backpropagation (BP), feedback alignment (FA), direct feedback alignment (DFA), and direct random target projection (DRTP)')
    # General
    parser.add_argument('--cpu', action='store_true', default=False, help='Disable CUDA and run on CPU.')
    # Dataset
    parser.add_argument('--dataset', type=str, choices = ['regression_synth', 'classification_synth', 'MNIST', 'CIFAR10', 'CIFAR10aug', 'CIFAR10DVS', 'DVSGesture'], default='CIFAR10DVS', help='Choice of the dataset: synthetic regression (regression_synth), synthetic classification (classification_synth), MNIST (MNIST), CIFAR-10 (CIFAR10), CIFAR-10 with data augmentation (CIFAR10aug). Synthetic datasets must have been generated previously with synth_dataset_gen.py. Default: MNIST.')
    # Save
    parser.add_argument('--save', action='store_true', default=False, help='Save the model after training.')
    # Training
    parser.add_argument('--train-mode', choices = ['BP','FA','DFA','DRTP','sDFA','shallow'], default='DFA', help='Choice of the training algorithm - backpropagation (BP), feedback alignment (FA), direct feedback alignment (DFA), direct random target propagation (DRTP), error-sign-based DFA (sDFA), shallow learning with all layers freezed but the last one that is BP-trained (shallow). Default: DRTP.')
    parser.add_argument('--optimizer', choices = ['SGD', 'NAG', 'Adam','AdamW', 'RMSprop'], default='AdamW', help='Choice of the optimizer - stochastic gradient descent with 0.9 momentum (SGD), SGD with 0.9 momentum and Nesterov-accelerated gradients (NAG), Adam (Adam), and RMSprop (RMSprop). Default: NAG.')
    parser.add_argument('--loss', choices = ['MSE', 'BCE', 'CE','CESmooth'], default='CE', help='Choice of loss function - mean squared error (MSE), binary cross entropy (BCE), cross entropy (CE, which already contains a logsoftmax activation function). Default: BCE.')
    parser.add_argument('--freeze-conv-layers', action='store_true', default=False, help='Disable training of convolutional layers and keeps the weights at their initialized values.')
    parser.add_argument('--fc-zero-init', action='store_true', default=False, help='Initializes fully-connected weights to zero instead of the default He uniform initialization.')
    parser.add_argument('--dropout', type=float, default=0, help='Dropout probability (applied only to fully-connected layers). Default: 0.')
    parser.add_argument('--trials', type=int, default=1, help='Number of training trials Default: 1.')
    parser.add_argument('--epochs', type=int, default=epochs, help='Number of training epochs Default: 100.')
    
    parser.add_argument('--use-mem', action='store_true', default=False, help='Whether to use membrame potential as output.')
    parser.add_argument('--time-steps', type=int, required=False, default=1, help='Time steps for each data input. Default: 15.0.')
    parser.add_argument('--batch-size', type=int, default=batch_size, help='Input batch size for training. Default: 100.')
    parser.add_argument('--test-batch-size', type=int, default=100, help='Input batch size for testing Default: 1000.')
    parser.add_argument('--lr', type=float, default=lr, help='Learning rate. Default: 1e-4.')
    parser.add_argument('--topology', type=str, default='CONV_32_3_1_1_0_CONV_128_3_1_1_0_FC_1000_FC_1000_FC_10', help='Choice of network topology. Format for convolutional layers: CONV_{output channels}_{kernel size}_{stride}_{padding}. Format for fully-connected layers: FC_{output units}.')
    parser.add_argument('--conv-act', type=str, choices = {'tanh', 'sigmoid', 'relu', 'lif', 'rlif'}, default='lif', help='Type of activation for the convolutional layers - Tanh (tanh), Sigmoid (sigmoid), ReLU (relu). Default: tanh.')
    parser.add_argument('--hidden-act', type=str, choices = {'tanh', 'sigmoid', 'relu', 'lif', 'rlif'}, default='lif', help='Type of activation for the fully-connected hidden layers - Tanh (tanh), Sigmoid (sigmoid), ReLU (relu). Default: tanh.')
    parser.add_argument('--beta', type=float, required=False, default=1, help='Beta parameter for the LIF activation function. Default: 0.5.')
    parser.add_argument('--thr', type=float, required=False, default=1, help='Threshold parameter for the LIF activation function. Default: 1.0.')
    parser.add_argument('--output-act', type=str, choices = {'sigmoid', 'tanh', 'none', 'lif', 'rlif'}, default='none', help='Type of activation for the network output layer - Sigmoid (sigmoid), Tanh (tanh), none (none). Default: sigmoid.')
    # Attack
    parser.add_argument('--attack', type=str, choices = {'fgsm', 'pgd', 'backdoor',
                                                         'hybfgsm', 'hybpgd', 'annfgsm', 'annpgd',\
                                                         'fgsmbb', 'pgdbb', 'hybfgsmbb', 'hybpgdbb', \
                                                         'annfgsmbb', 'annpgdbb'}, default=None, help='Enable adversarial attack.')
    parser.add_argument('--use-rate', action='store_true', default=False, help='If True, use rate based attack.')
    parser.add_argument('--attack-iter', type=int, default=-1, help='Number of iterations for the attack. Default: 10.')
    parser.add_argument('--attack-eps', type=float, default=0.5, help='Epsilon value for the attack. Default: 0.3.')
    parser.add_argument('--attack-alpha', nargs='+', type=int, default=[2], help='Alpha value for the attack. Default: 2/255.')
    parser.add_argument('--pretrained', type=str, default=None, help='Path to the pretrained model for the attack.')
    parser.add_argument('--proportion', type=float, default=0.5, help='Proportion of poisoned data samples.' )
    parser.add_argument('--source-label', type=int, default=5, help='Source class of poisoned data samples.' )
    parser.add_argument('--target-label', type=int, default=1, help='Target class of poisoned data samples.' )
    # Fisher Information
    parser.add_argument('--fisher', action='store_true', default=False, help='Measure Fisher Information during traning phase.' )
    parser.add_argument('--fisher-samples', nargs='+', type=int, default=[], help='Measure Fisher Information during traning phase.' )
    
    args = parser.parse_args()
    # print(args)
    args = parser.parse_args()
    command_line = ' '.join(sys.argv)

    print('\n')
    print(command_line)
    print('\n')
    # seed_everything()
    (device, train_loader, traintest_loader, test_loader) = setup.setup(args)
    best = train.train(args, device, train_loader, traintest_loader, test_loader)

    return best

if __name__ == '__main__':
    # main(epochs=100,lr=1e-4, batch_size=60) # BP CIFAR10 DVS
    import os
    print(os.access('./DATASETS/events_np', os.W_OK))
    main(epochs=200,lr=1e-4, batch_size=24)