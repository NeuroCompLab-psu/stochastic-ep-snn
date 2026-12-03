import torch
import torch.nn.functional as F
import numpy as np
import torchvision

# from neuron import LIF
from lif import LIF

import torch.nn.functional as F
from tqdm import tqdm
import random
seed = 0
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

def my_sigmoid(x):
    return (1/(1+torch.exp(-4*(x-0.5))))

def my_hard_sig(x):
    return ((1+F.hardtanh(x-1))*0.5)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
#Hyperparams
batch_size_train = 100
batch_size_test = 1024
free_phase_time = 200
nudge_phase_time = 20
beta_nudge = 0.1
num_classes = 10
nu = [2e-4, 5e-4] 
v_li = .1

'''
Best 0.9192
batch_size_train = 32
batch_size_test = 1024
free_phase_time = 200
nudge_phase_time = 20
beta_nudge = 0.5
num_classes = 10
nu = [5e-4, 2e-4, 1e-4] 
v_li = .2
vth = 0.4
dv = 0.9
'''

#Data
train_loader = torch.utils.data.DataLoader(
  torchvision.datasets.MNIST('./mnist/', train=True, download=True,
                             transform=torchvision.transforms.Compose([
                               torchvision.transforms.ToTensor(),
                               torchvision.transforms.Normalize(mean=(0.0,), std=(1.0,))
                                # torchvision.transforms.Normalize(
                                #  (0.1307,), (0.3081,))
                             ])),
  batch_size=batch_size_train, shuffle=True)

test_loader = torch.utils.data.DataLoader(
  torchvision.datasets.MNIST('./mnist/', train=False, download=True,
                             transform=torchvision.transforms.Compose([
                               torchvision.transforms.ToTensor(),
                               torchvision.transforms.Normalize(mean=(0.0,), std=(1.0,))
                             ])),
  batch_size=batch_size_test, shuffle=True)

#Init Codes
def init_weights(neurons_layer_shapes):
    weights = []
    for i in range(len(neurons_layer_shapes) - 2):
        weights.append(0.01 * torch.FloatTensor(neurons_layer_shapes[i], neurons_layer_shapes[i + 1]).normal_(0,1).to(device))
    weights.append(0.1 * torch.FloatTensor(neurons_layer_shapes[-2], neurons_layer_shapes[-1]).normal_(0,1).to(device))
    return weights

def init_layers(neurons_layer_shapes, batch_size = 1, **kwargs):
    layers = []
    for i in range(len(neurons_layer_shapes)):
        layers.append(LIF(shape=(batch_size,neurons_layer_shapes[i]),
                          vth = kwargs.pop("vth", 1),
                          dv = kwargs.pop("dv", 0.01),
                          refrac = kwargs.pop("refrac", 0.5),
                          rho_decay = kwargs.pop("rho_decay", 0.1)))
    return layers

def one_hot(position, num_class):
    vec_list = []
    for i in range(len(position)):
        v = torch.zeros(num_class)
        v[position[i]] = 1.
        vec_list.append(v)
    return torch.stack(vec_list)

def init_readouts(neurons_layer_shapes):
    return [torch.rand(size=(num_classes, s)).to(device) for s in neurons_layer_shapes]

#Algo
def run_network(layers, weights, input_current, label = None,  phase = 'free'):
    time_steps = free_phase_time if phase == 'free' else nudge_phase_time
    beta = 0 if phase == 'free' else beta_nudge
    beta = beta*(torch.randint(2, size=()).float()*2-1)
    nudge_rho = layers[-1].rho
    mem = torch.zeros((time_steps, layers[1].rho.shape[0], layers[1].rho.shape[1]), device=layers[1].rho.device)
    for t in range(time_steps):
        input_0 = input_current
        input_i = []
        
        for i in range(len(weights) - 1):
            input_i.append(my_sigmoid(torch.mm(layers[i].s,weights[i]) + torch.mm(layers[i+2].s,weights[i+1].T)))
        nudge_value = 0
        if beta:
            nudge_value = (v_li*(nudge_rho) - F.one_hot(label, num_classes=num_classes))
        input_2 = my_sigmoid(torch.mm(layers[-2].s,weights[-1])) - beta * nudge_value
        layers[0](input_0)
        for i in range(len(weights) - 1):
            layers[i+1](input_i[i])
        layers[-1](input_2)

        if phase == 'nudge':
            for i in range(len(weights)):
                grad = torch.mean((torch.bmm(layers[i].s.reshape(layers[i].v.shape[0],-1,1).float(), 
                                                          torch.permute(layers[i+1].rho_rate.reshape(batch_size_train,-1,1), (0,2,1)))), axis=0)
                grad += torch.mean((torch.bmm(layers[i].rho_rate.reshape(layers[i].v.shape[0],-1,1),
                                                         torch.permute(layers[i+1].s.reshape(batch_size_train,-1,1).float(), (0,2,1)))), axis=0)
                weights[i] += grad * nu[i]/beta
                del grad
        # if phase == 'free':
        #     print(f'At Step {t}')
        #     for l in layers:
        #         print(l.v.mean(), l.v.std(), l.v.min(), l.v.max())
        mem[t] = layers[1].v
    torch.save(mem, 'eqspike_mem_free.pt' if phase == 'free' else 'eqspike_mem_nudge.pt')
    return layers, weights


if __name__ == '__main__':
    neurons_layer_shapes = [784, 100, 10]
    vth = torch.tensor(0.4)
    dv = torch.tensor(0.5)
    weights = init_weights(neurons_layer_shapes)
    max_acc = -1
    for e in range(5):
        correct = 0
        total = 0
        for id, batch in enumerate(tqdm(train_loader)):
            train_data, train_label = batch
            layers = init_layers(neurons_layer_shapes, len(train_label), dv=dv, vth=vth)
            train_data = train_data.reshape(len(train_label), -1).to(device)
            train_label = train_label.to(device)

            #Free phase
            layers, weights = run_network(layers, weights, train_data, phase='free')

            rho_f = []
            for i in range(len(layers)):
                rho_f.append(layers[i].rho)

            # Nudge Phase
            layers, weights = run_network(layers, weights, train_data, label=train_label, phase='nudge')
            rho_n = []
            for i in range(len(layers)):
                rho_n.append(layers[i].rho)

            pred = rho_f[-1].argmax(dim=1)
            correct += ((pred == train_label.reshape(train_label.shape[0]))).sum()
            total += train_label.shape[0]
            max_acc = max(max_acc, correct/total)

            if e % 5 == 0 and e != 0:
                nu = [nu[i]/2 for i in range(len(nu))]
            # if id % 1000 and id != 0:
                # print(f'Iteration {id}  Acc = {(correct/total).item()}')
        print(f'Epoch {e} Max Accuracy = {max_acc.item()} Acc = {(correct/total).item()}')

        correct = 0
        total = 0
        # Test
        for id, batch in enumerate(tqdm(test_loader)):
            train_data, train_label = batch
            layers = init_layers(neurons_layer_shapes, len(train_label), dv=dv, vth=vth)
            train_data = train_data.reshape(len(train_label), -1).to(device)
            train_label = train_label.to(device)

            #Free phase
            layers, weights = run_network(layers, weights, train_data, phase='free')

            rho_f = []
            for i in range(len(layers)):
                rho_f.append(layers[i].rho)

            pred = rho_f[-1].argmax(dim=1)
            correct += ((pred == train_label.reshape(train_label.shape[0]))).sum()
            total += train_label.shape[0]
        print(f'Epoch {e} Test Acc = {(correct/total).item()}')
                
            