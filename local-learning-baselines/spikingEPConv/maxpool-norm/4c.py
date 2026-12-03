from typing import Sequence, Union, Tuple, Callable
# https://github.com/QUVA-Lab/artemis/
import numpy as np
import torch

import torchvision
from eq_prop import run_inference, \
    initialize_states, initialize_params, \
    run_eqprop_training_update, output_from_state, LayerParams, IDynamicLayer
import numpy as np
from quantized_eqprop import EncodingDecodingConvLayer, EncodingDecodingNeuronLayer
import gc
import random
seed = 0
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)
"""
Re-implmentation of equilibrium propagation with a functional neuron interface.  
"""
def percent_argmax_incorrect(prediction, y):

    pred_ixs = torch.argmax(prediction, dim=1)
    true_ixs = torch.argmax(y, dim=1)
    return 100*torch.mean((pred_ixs!=true_ixs).float())

def report_score_from_result(result):
    epoch, test_error, train_error = result[-1, 'epoch'], result[-1, 'test_error'], result[-1, 'train_error']
    return f'Epoch: {epoch:.3g}, Test Error: {test_error:.3g}%, Train Error: {train_error:.3g}'

PLOT_MODE = True

USE_CUDA_WHEN_AVAILABLE = True


def set_use_cuda(state):
    global USE_CUDA_WHEN_AVAILABLE
    USE_CUDA_WHEN_AVAILABLE = state

from tqdm import tqdm
def experiment_cifar10_eqprop_torch(
        # layer_constructor: Callable[[int, LayerParams], IDynamicLayer],
        n_epochs = 10,
        hidden_sizes = (500, ),
        minibatch_size = 20,
        beta = .5,
        epsilons = '0.1/t**0.2',
        lambdas = None,
        quantizer = 'sigma_delta',
        random_flip_beta = True,
        learning_rate = .05,
        n_negative_steps = 20,
        n_positive_steps = 4,
        initial_weight_scale = 1.,
        skip_zero_epoch_test = False,
        n_test_samples = 10000,
        prop_direction: Union[str, Tuple]='neutral',
        bidirectional = True,
        renew_activations = False,
        do_fast_forward_pass = False,
        rebuild_coders = True,
        l2_loss = None,
        splitstream = False,
        seed = 1234,
        mean_scale = 1.,
        std_scale = 3.,
        ):

    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() and USE_CUDA_WHEN_AVAILABLE else 'cpu'
    if device=='cuda':
        torch.set_default_tensor_type(torch.cuda.FloatTensor)
    print(f'Using Device: {device}')

    print('Params:\n' + '\n'.join(list(f'  {k} = {v}' for k, v in locals().items())))


    transform_train = torchvision.transforms.Compose([torchvision.transforms.RandomHorizontalFlip(0.5),
                                                          torchvision.transforms.RandomCrop(size=[32,32], padding=4, padding_mode='edge'),
                                                          torchvision.transforms.ToTensor(), 
                                                          torchvision.transforms.Normalize(mean=(mean_scale*0.4914, mean_scale*0.4822, mean_scale*0.4465), 
                                                                                           std=(std_scale*0.2023, std_scale*0.1994, std_scale*0.2010)) ])   

    transform_test = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), 
                                                     torchvision.transforms.Normalize(mean=(mean_scale*0.4914, mean_scale*0.4822, mean_scale*0.4465), 
                                                                                      std=(std_scale*0.2023, std_scale*0.1994, std_scale*0.2010)) ]) 

    trainset = torchvision.datasets.CIFAR10('../data', train=True, transform=transform_train, download=True)
    testset = torchvision.datasets.CIFAR10('../data', train=False, transform=transform_test, download=True)
    print(len(trainset)/minibatch_size, len(testset)/minibatch_size)
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=minibatch_size, shuffle=True, generator=torch.Generator(device='cuda'))
    test_loader = torch.utils.data.DataLoader(testset, batch_size=minibatch_size, shuffle=False)
    
    layer_sizes = [[3,32,32],[64, 3, 1, 1, 1], [128, 3, 1, 1, 1], [256, 3, 1, 1, 1], [120], [10]]
    layer_constructor = [EncodingDecodingConvLayer.get_simple_constructor(epsilons=epsilons, 
                                                                            lambdas=lambdas, 
                                                                            quantizer=quantizer),
                        EncodingDecodingNeuronLayer.get_simple_constructor(epsilons=epsilons, 
                                                                            lambdas=lambdas, 
                                                                            quantizer=quantizer)] 
    training_states = initialize_states(
        layer_constructor=layer_constructor,
        layer_sizes=layer_sizes,
        n_samples=minibatch_size,
        params = initialize_params(
            layer_sizes=layer_sizes,
            initial_weight_scale=initial_weight_scale,
            )
        )
    if isinstance(prop_direction, str):
        fwd_prop_direction, backward_prop_direction = prop_direction, prop_direction
    else:
        fwd_prop_direction, backward_prop_direction = prop_direction
    
    
    def do_test(epoch, training_states):
        # n_samples = n_test_samples if n_test_samples is not None else len(x_test)
        correct = 0
        total = 0
        for i, (x, y) in enumerate(tqdm(test_loader)):
            x, y = x.to(device), y.to(device)
            n_samples = y.shape[0]
            prediction = run_inference(
                    x_data=x,
                    states=initialize_states(
                        layer_constructor=layer_constructor,
                        layer_sizes=layer_sizes,
                        params=[s.params for s in training_states],
                        n_samples=n_samples
                        ),
                    n_steps=n_negative_steps,
                    prop_direction=fwd_prop_direction,
                    )
            correct += (torch.argmax(prediction, dim=1) == y).sum().item()
            total += n_samples
            torch.cuda.empty_cache()
        print(f'Epoch: {epoch:.3g}, Iter: {i}, Accuracy: {correct/total:.3g}%')

        # return dict(iter=i, epoch=epoch, train_error=train_error, test_error=test_error, val_error=val_error)
    # this_beta = beta*(torch.randint(2, size=(n_positive_steps,)).float()*2-1) if random_flip_beta else beta
    with torch.no_grad():
        for epoch in range(n_epochs):
            correct = 0
            total = 0
            for x_data_sample, y_data_sample in tqdm(train_loader):
                x_data_sample, y_data_sample = x_data_sample.to(device), y_data_sample.to(device)
                y_data_sample = torch.nn.functional.one_hot(y_data_sample, num_classes=10)
                training_states, train_results = run_eqprop_training_update(x_data=x_data_sample, y_data=y_data_sample, layer_states = training_states, beta=beta, 
                                                            random_flip_beta=random_flip_beta, layer_sizes=layer_sizes, learning_rate=learning_rate, 
                                                            layer_constructor=layer_constructor, bidirectional=bidirectional, l2_loss=l2_loss, 
                                                            renew_activations=renew_activations, n_negative_steps=n_negative_steps, 
                                                            n_positive_steps=n_positive_steps, prop_direction=prop_direction, splitstream=splitstream)
                prediction = output_from_state(train_results)
                for s in training_states:
                    s.stepper.t = 1
                correct += (torch.argmax(prediction, dim=1) == torch.argmax(y_data_sample, dim=1)).sum().item()
                total += y_data_sample.shape[0]
                torch.cuda.empty_cache()
            # if (i*minibatch_size) % (x_train.shape[0] / 2) == 0:
            print(f'Epoch {epoch:.3g}: Accuracy {correct/total:.3g}%')
            do_test(epoch, training_states)
        do_test(epoch, training_states)

quantizer = 'sigma_delta'
# for beta in [0.1, 0.3, 0.5, 0.7, 1., 0.05, 0.01]:
for bs in [20, 25, 100, 125, 200]:
    eps_init = 0.1
    eps_exp = 0.2
    lambda_init = 0.1
    lambda_exp = 0.1
    epsilons = f'{eps_init}/t**{eps_exp}'
    lambdas = f'{lambda_init}/t**{lambda_exp}'
    experiment_cifar10_eqprop_torch(
        epsilons = epsilons,
        lambdas = lambdas,
        quantizer = quantizer,
        hidden_sizes = [500, 256, 128],
        n_epochs = 20,
        minibatch_size = bs, # 150
        n_negative_steps = 200, #250,
        n_positive_steps = 15, #25,
        initial_weight_scale = 1.,
        beta = 0.3,
        mean_scale = 1.,
        std_scale = 3.,
        learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
        skip_zero_epoch_test = True,
        random_flip_beta = False,
        renew_activations = True,
        splitstream = False,
    )

'''
38.5%
quantizer = 'sigma_delta'
eps_init = 0.3
eps_exp = 0.1
lambda_init = 0.3
lambda_exp = 0.1
epsilons = f'{eps_init}/t**{eps_exp}'
lambdas = f'{lambda_init}/t**{lambda_exp}'
experiment_cifar10_eqprop_torch(
    epsilons = epsilons,
    lambdas = lambdas,
    quantizer = quantizer,
    hidden_sizes = [500, 256, 128],
    n_epochs = 30,
    minibatch_size = 125, # 150
    n_negative_steps = 300, #250,
    n_positive_steps = 30, #25,
    beta = 1.,
    learning_rate =  (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(),
    skip_zero_epoch_test = True,
    random_flip_beta = True,
    splitstream = True,
)
'''
