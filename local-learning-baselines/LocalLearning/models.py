# -*- coding: utf-8 -*-

"""
------------------------------------------------------------------------------

Copyright (C) 2019 Université catholique de Louvain (UCLouvain), Belgium.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

------------------------------------------------------------------------------

 "models.py" - Construction of arbitrary network topologies.
 
 Project: DRTP - Direct Random Target Projection

 Authors:  C. Frenkel and M. Lefebvre, Université catholique de Louvain (UCLouvain), 09/2019

 Cite/paper: C. Frenkel, M. Lefebvre and D. Bol, "Learning without feedback:
             Fixed random learning signals allow for feedforward training of deep neural networks,"
             Frontiers in Neuroscience, vol. 15, no. 629892, 2021. doi: 10.3389/fnins.2021.629892

------------------------------------------------------------------------------
"""



import torch
import torch.nn as nn
import torch.nn.functional as F
import function
from module import FA_wrapper, TrainingHook
import snntorch
from snntorch import utils
from snntorch import surrogate
class NetworkBuilder(nn.Module):
    """
    This version of the network builder assumes stride-2 pooling operations.
    """
    def __init__(self, topology, input_size, input_channels, label_features, train_batch_size, train_mode, dropout, 
                 conv_act, hidden_act, output_act, fc_zero_init, act_args, loss, use_mem, fisher, device):
        super(NetworkBuilder, self).__init__()
        self.apply_softmax = (output_act == "none") and (loss == "CE")

        self.layers = nn.ModuleList()
        if (train_mode == "DFA") or (train_mode == "sDFA"):
            self.y = torch.zeros(train_batch_size, label_features, device=device)
            self.y.requires_grad = False
        else:
            self.y = None
        
        self.spiking = True if (conv_act == "lif" or conv_act == "rlif" or hidden_act == 'lif' or hidden_act == 'rlif') else False
        topology = topology.split('_')
        topology_layers = []
        num_layers = 0
        for elem in topology:
            if not any(i.isdigit() for i in elem):
                num_layers += 1
                topology_layers.append([])
            topology_layers[num_layers-1].append(elem)
        for i in range(num_layers):
            layer = topology_layers[i]
            try:
                if layer[0] == "CONV":
                    in_channels  = input_channels if (i==0) else out_channels
                    out_channels = int(layer[1])
                    input_dim    = input_size if (i==0) else int(output_dim/2) #/2 accounts for pooling operation of the previous convolutional layer
                    output_dim   = int((input_dim - int(layer[2]) + 2*int(layer[4]))/int(layer[3]))+1
                    self.layers.append(CNN_block(
                                       in_channels=in_channels,
                                       out_channels=int(layer[1]),
                                       kernel_size=int(layer[2]),
                                       stride=int(layer[3]),
                                       padding=int(layer[4]),
                                       bias=True,
                                       activation=conv_act,
                                       activation_args=act_args,
                                       dim_hook=[label_features,out_channels,output_dim,output_dim],
                                       label_features=label_features,
                                       train_mode=train_mode,
                                       pool = bool(layer[5]),
                                       ))
                elif layer[0] == "FC":
                    if (i==0):
                        input_dim = pow(input_size,2)*input_channels 
                        self.conv_to_fc = 0
                    elif topology_layers[i-1][0]=="CONV":
                        input_dim = pow(int(output_dim/2),2)*int(topology_layers[i-1][1]) #/2 accounts for pooling operation of the previous convolutional layer
                        self.conv_to_fc = i
                    else:
                        input_dim = output_dim
                    output_dim = int(layer[1])
                    output_layer = (i == (num_layers-1))
                    output_act_ = 'none' if self.spiking else output_act
                    self.layers.append(FC_block(
                                       in_features=input_dim,
                                       out_features=output_dim,
                                       bias=True,
                                       activation=output_act_ if output_layer else hidden_act,
                                       activation_args=act_args,
                                       dropout=dropout,
                                       dim_hook=None if output_layer else [label_features,output_dim],
                                       label_features=label_features,
                                       fc_zero_init=fc_zero_init,
                                       train_mode=("BP" if (train_mode != "FA") else "FA") if output_layer else train_mode
                                       ))
                else:
                    raise NameError("=== ERROR: layer construct " + str(elem) + " not supported")
            except ValueError as e:
                raise ValueError("=== ERROR: unsupported layer parameter format: " + str(e))
        # for l in self.layers:
        #     if isinstance(l, FC_block):
        #         torch.nn.init.zeros_(l.fc.bias)
        #     elif isinstance(l, CNN_block):
        #         torch.nn.init.zeros_(l.conv.bias)
        if self.spiking and output_act != 'none':
            self.out_act = snntorch.Leaky(beta=act_args['beta'], threshold=act_args['thr'], reset_mechanism='subtract', init_hidden=True, output=True)
        else:
            self.out_act = nn.Identity()
        self.use_mem = use_mem
        self.fisher = fisher

    def _forward(self, x, labels):
        if self.spiking:
            for i in range(len(self.layers)):
                if i == self.conv_to_fc:
                    x = x.reshape(x.size(0), -1)
                x = self.layers[i](x, labels, self.y)
            
            if x.requires_grad and (self.y is not None):
                if self.apply_softmax:
                    self.y.data = F.softmax(input=x.data, dim=1)
                    # self.y.data.copy_() # in-place update, only happens with (s)DFA
                else:
                    self.y.data = x.data
                    # self.y.data.copy_(x.data) # in-place update, only happens with (s)DFA
            if isinstance(self.out_act, snntorch.Leaky):
                x, mem = self.out_act(x)
                if self.use_mem:
                    return mem
            else:
                x = self.out_act(x)
            return x
        else:
            for i in range(len(self.layers)):
                if i == self.conv_to_fc:
                    x = x.reshape(x.size(0), -1)
                x = self.layers[i](x, labels, self.y)
            
            if x.requires_grad and (self.y is not None):
                if self.apply_softmax:
                    self.y.data = F.softmax(input=x.data, dim=1) # in-place update, only happens with (s)DFA
                else:
                    self.y.data = x.data # in-place update, only happens with (s)DFA
            
            return x
    
    def forward(self, data, labels, num_steps=10):
        if self.spiking:
            spk_rec = [] # record spikes over time
            utils.reset(self)  # reset/initialize hidden states for all LIF neurons in net
            for l in self.layers:
                if isinstance(l.act.act, snntorch.RLeaky):
                    l.act.act.reset_hidden()  # reset hidden state to 0's
                    l.act.act.detach_hidden()
                    l.act.act.init_rleaky()
                if isinstance(l.act.act, snntorch.Leaky):
                    l.act.act.reset_hidden()  # reset hidden state to 0's
                    l.act.act.detach_hidden()
                    l.act.act.init_leaky()
            for step in range(num_steps): # loop over time
                input_img = data[:,step,:,:,:] if len(data.shape) == 5 else data
                spk_out = self._forward(input_img, labels) # one time step of the forward-pass
                spk_rec.append(spk_out) # record spikes
            if self.use_mem:
                return spk_rec[-1]
            if self.fisher:
                return spk_rec
            return torch.stack(spk_rec).sum(dim=0) # return summed spikes over time
        else:
            return self._forward(data, labels)
            spk_rec = []
            for step in range(num_steps): # loop over time
                
                input_img = data[step] if len(data.shape) == 4 else data
                spk_out = self._forward(data, labels) # one time step of the forward-pass
                spk_rec.append(spk_out) # record spikes
            # return self._forward(data, labels)
            return torch.stack(spk_rec).sum(dim=0) # return summed spikes over time


class FC_block(nn.Module):
    def __init__(self, in_features, out_features, bias, activation, activation_args, dropout, dim_hook, label_features, fc_zero_init, train_mode):
        super(FC_block, self).__init__()
        
        self.dropout = dropout
        self.fc = nn.Linear(in_features=in_features, out_features=out_features, bias=bias)
        if fc_zero_init:
            torch.zero_(self.fc.weight.data)
        if train_mode == 'FA':
            self.fc = FA_wrapper(module=self.fc, layer_type='fc', dim=self.fc.weight.shape)
        if activation == "lif":
            self.act = Activation(activation, activation_args)
        elif activation == "rlif":
            self.act = Activation(activation, activation_args, linear_features=out_features)
        else:
            self.act = Activation(activation)
        if dropout != 0:
            self.drop = nn.Dropout(p=dropout)
        self.hook = TrainingHook(label_features=label_features, dim_hook=dim_hook, train_mode=train_mode)

    def forward(self, x, labels, y):
        if self.dropout != 0:
            x = self.drop(x)
        x = self.fc(x)
        
        x = self.act(x)
        x = self.hook(x, labels, y)
        return x


class CNN_block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias, activation, activation_args, dim_hook, label_features, train_mode, pool=True):
        super(CNN_block, self).__init__()
        
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
        if train_mode == 'FA':
            self.conv = FA_wrapper(module=self.conv, layer_type='conv', dim=self.conv.weight.shape, stride=stride, padding=padding)
        if activation == "lif":
            self.act = Activation(activation, activation_args)
        elif activation == "rlif":
            self.act = Activation(activation, activation_args, conv2d_channels=out_channels, kernel_size=kernel_size)
        else:
            self.act = Activation(activation)
        if pool: 
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            self.pool = None
        self.hook = TrainingHook(label_features=label_features, dim_hook=dim_hook, train_mode=train_mode)

    def forward(self, x, labels, y):
        x = self.conv(x)
        x = self.act(x)
        x = self.hook(x, labels, y)
        if self.pool:
            x = self.pool(x)
        return x


class Activation(nn.Module):
    def __init__(self, activation, activation_args=None, linear_features=None, conv2d_channels=None, kernel_size=None):
        super(Activation, self).__init__()
        
        if activation == "tanh":
            self.act = nn.Tanh()
        elif activation == "sigmoid":
            self.act = nn.Sigmoid()
        elif activation == "relu":
            self.act = nn.ReLU()
        elif activation == "lif":
            self.act = snntorch.Leaky(beta=activation_args['beta'], threshold=activation_args['thr'], reset_mechanism='subtract', init_hidden=True)
        elif activation == "rlif":
            if linear_features is not None:
                self.act = snntorch.RLeaky(beta=activation_args['beta'], threshold=activation_args['thr'], reset_mechanism='subtract', all_to_all=True, init_hidden=True,
                                      linear_features=linear_features)
            elif conv2d_channels is not None:
                self.act = snntorch.RLeaky(beta=activation_args['beta'], threshold=activation_args['thr'], reset_mechanism='subtract', all_to_all=True, init_hidden=True,
                                      conv2d_channels=conv2d_channels, kernel_size=kernel_size)
        elif activation == "none":
            self.act = None
        else:
            raise NameError("=== ERROR: activation " + str(activation) + " not supported")

    def forward(self, x):
        if self.act == None:
            return x
        else:
            return self.act(x)


class NetworkBuilderANN(nn.Module):
    """
    This version of the network builder assumes stride-2 pooling operations.
    """
    def __init__(self, topology, input_size, input_channels, label_features, train_batch_size, train_mode, dropout, 
                 conv_act, hidden_act, output_act, fc_zero_init, act_args, loss, use_mem, fisher, device):
        super(NetworkBuilderANN, self).__init__()
        self.apply_softmax = (output_act == "none") and (loss == "CE")

        self.layers = nn.ModuleList()
        if (train_mode == "DFA") or (train_mode == "sDFA"):
            self.y = torch.zeros(train_batch_size, label_features, device=device)
            self.y.requires_grad = False
        else:
            self.y = None
        
        topology = topology.split('_')
        topology_layers = []
        num_layers = 0
        for elem in topology:
            if not any(i.isdigit() for i in elem):
                num_layers += 1
                topology_layers.append([])
            topology_layers[num_layers-1].append(elem)
        for i in range(num_layers):
            layer = topology_layers[i]
            try:
                if layer[0] == "CONV":
                    in_channels  = input_channels if (i==0) else out_channels
                    out_channels = int(layer[1])
                    input_dim    = input_size if (i==0) else int(output_dim/2) #/2 accounts for pooling operation of the previous convolutional layer
                    output_dim   = int((input_dim - int(layer[2]) + 2*int(layer[4]))/int(layer[3]))+1
                    self.layers.append(CNN_block(
                                       in_channels=in_channels,
                                       out_channels=int(layer[1]),
                                       kernel_size=int(layer[2]),
                                       stride=int(layer[3]),
                                       padding=int(layer[4]),
                                       bias=True,
                                       activation=conv_act,
                                       activation_args=act_args,
                                       dim_hook=[label_features,out_channels,output_dim,output_dim],
                                       label_features=label_features,
                                       train_mode=train_mode
                                       ))
                elif layer[0] == "FC":
                    if (i==0):
                        input_dim = pow(input_size,2)*input_channels 
                        self.conv_to_fc = 0
                    elif topology_layers[i-1][0]=="CONV":
                        input_dim = pow(int(output_dim/2),2)*int(topology_layers[i-1][1]) #/2 accounts for pooling operation of the previous convolutional layer
                        self.conv_to_fc = i
                    else:
                        input_dim = output_dim
                    output_dim = int(layer[1])
                    output_layer = (i == (num_layers-1))
                    self.layers.append(FC_block(
                                       in_features=input_dim,
                                       out_features=output_dim,
                                       bias=True,
                                       activation=output_act if output_layer else hidden_act,
                                       activation_args=act_args,
                                       dropout=dropout,
                                       dim_hook=None if output_layer else [label_features,output_dim],
                                       label_features=label_features,
                                       fc_zero_init=fc_zero_init,
                                       train_mode=("BP" if (train_mode != "FA") else "FA") if output_layer else train_mode
                                       ))
                else:
                    raise NameError("=== ERROR: layer construct " + str(elem) + " not supported")
            except ValueError as e:
                raise ValueError("=== ERROR: unsupported layer parameter format: " + str(e))

    def forward(self, x, labels, num_steps=10):
        for i in range(len(self.layers)):
            if i == self.conv_to_fc:
                x = x.reshape(x.size(0), -1)
            x = self.layers[i](x, labels, self.y)
        
        if x.requires_grad and (self.y is not None):
            if self.apply_softmax:
                self.y.data = F.softmax(input=x.data, dim=1) # in-place update, only happens with (s)DFA
            else:
                self.y.data = x.data # in-place update, only happens with (s)DFA
        
        return x

class NetworkBuilderRateSNN(nn.Module):
    """
    This version of the network builder assumes stride-2 pooling operations.
    """
    def __init__(self, topology, input_size, input_channels, label_features, train_batch_size, train_mode, dropout, 
                 conv_act, hidden_act, output_act, fc_zero_init, act_args, loss, use_mem, fisher, device):
        super(NetworkBuilderRateSNN, self).__init__()
        
        self.apply_softmax = (output_act == "none") and (loss == "CE")
        self.layers = nn.ModuleList()
        if (train_mode == "DFA") or (train_mode == "sDFA"):
            self.y = torch.zeros(train_batch_size, label_features, device=device)
            self.y.requires_grad = False
        else:
            self.y = None
        
        topology = topology.split('_')
        topology_layers = []
        num_layers = 0
        for elem in topology:
            if not any(i.isdigit() for i in elem):
                num_layers += 1
                topology_layers.append([])
            topology_layers[num_layers-1].append(elem)
        for i in range(num_layers):
            layer = topology_layers[i]
            try:
                if layer[0] == "CONV":
                    in_channels  = input_channels if (i==0) else out_channels
                    out_channels = int(layer[1])
                    input_dim    = input_size if (i==0) else int(output_dim/2) #/2 accounts for pooling operation of the previous convolutional layer
                    output_dim   = int((input_dim - int(layer[2]) + 2*int(layer[4]))/int(layer[3]))+1
                    self.layers.append(CNN_block_rate(
                                       in_channels=in_channels,
                                       out_channels=int(layer[1]),
                                       kernel_size=int(layer[2]),
                                       stride=int(layer[3]),
                                       padding=int(layer[4]),
                                       bias=True,
                                       activation=conv_act,
                                       activation_args=act_args,
                                       dim_hook=[label_features,out_channels,output_dim,output_dim],
                                       label_features=label_features,
                                       train_mode=train_mode
                                       ))
                elif layer[0] == "FC":
                    if (i==0):
                        input_dim = pow(input_size,2)*input_channels 
                        self.conv_to_fc = 0
                    elif topology_layers[i-1][0]=="CONV":
                        input_dim = pow(int(output_dim/2),2)*int(topology_layers[i-1][1]) #/2 accounts for pooling operation of the previous convolutional layer
                        self.conv_to_fc = i
                    else:
                        input_dim = output_dim
                    output_dim = int(layer[1])
                    output_layer = (i == (num_layers-1))
                    
                    self.layers.append(FC_block_rate(
                                       in_features=input_dim,
                                       out_features=output_dim,
                                       bias=True,
                                       activation= 'none' if output_layer else hidden_act,
                                       activation_args=act_args,
                                       dropout=dropout,
                                       dim_hook=None if output_layer else [label_features,output_dim],
                                       label_features=label_features,
                                       fc_zero_init=fc_zero_init,
                                       train_mode=("BP" if (train_mode != "FA") else "FA") if output_layer else train_mode
                                       ))
                else:
                    raise NameError("=== ERROR: layer construct " + str(elem) + " not supported")
            except ValueError as e:
                raise ValueError("=== ERROR: unsupported layer parameter format: " + str(e))
        self.out_act = snntorch.Leaky(beta=act_args['beta'], threshold=act_args['thr'],
                                 spike_grad=surrogate.StraightThroughEstimator.apply,
                                 reset_mechanism='subtract', init_hidden=True, output=True)
        self.use_mem = use_mem
        self.T = act_args['time_steps']
    def forward(self, x, labels, num_steps=1):
        
        for l in self.layers:
            if isinstance(l.lif, snntorch.RLeaky):
                l.lif.reset_hidden()  # reset hidden state to 0's
                l.lif.detach_hidden()
                l.lif.init_rleaky()
            if isinstance(l.lif, snntorch.Leaky):
                l.lif.reset_hidden()  # reset hidden state to 0's
                l.lif.detach_hidden()
                l.lif.init_leaky()
        for i in range(len(self.layers)):
            if i == self.conv_to_fc:
                if len(x.shape) ==5:
                    x = x.reshape(x.size(0), x.size(1), -1)
                else:
                    x = x.reshape(x.size(0), -1)
            x = self.layers[i](x, labels, self.y)

        spike_out = []
        for t in range(self.T):
            s, mem = self.out_act(x)
            spike_out.append(s)
        if self.use_mem:
            x = mem
        else:
            x = torch.stack(spike_out, dim=0).sum(0)
        if x.requires_grad and (self.y is not None):
            if self.apply_softmax:
                self.y.data = F.softmax(input=x.data, dim=1) # in-place update, only happens with (s)DFA
            else:
                self.y.data = x.data # in-place update, only happens with (s)DFA
        return x

class RateBp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, beta):
        ctx.save_for_backward(x, out, torch.tensor(beta))
        return out
    
    @staticmethod
    def backward(ctx, grad_output):
        x, out, beta = ctx.saved_tensors
        gamma = 0.2
        ext = 1 #
        des = 1
        grad = (x>=1-beta).float()*(x<=1+ext).float()*(des-gamma+gamma*beta)/(beta+ext) + (x<=1-beta).float()*(x>=0).float()*gamma

        if len(grad.shape) == 4:
            grad = grad.expand(grad_output.shape[0], -1, -1, -1, -1)
        elif len(grad.shape) == 2:
            grad = grad.expand(grad_output.shape[0], -1, -1)
        grad_input = grad_output * grad
        return grad_input, None, None
        

class RateBp3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, beta):
        ctx.save_for_backward(x, out, torch.tensor(beta))
        return out
    
    @staticmethod
    def backward(ctx, grad_output):
        x, out, beta = ctx.saved_tensors
        x = x
        out = out.mean(0)
        mask1 = (x > 0.)
        grad_rate1 = torch.where(mask1, out / x, torch.zeros_like(x))
        grad_rate1 = grad_rate1.sum().item() / (mask1.float().sum().item()+0.001)
        grad_rate = mask1.float() * grad_rate1
        # if len(grad_rate.shape) == 4:
        #     grad_rate = grad_rate.expand(grad_output.shape[0], -1, -1, -1, -1)
        # elif len(grad_rate.shape) == 2:
        #     grad_rate = grad_rate.expand(grad_output.shape[0], -1, -1)
        
        grad_input = grad_output * grad_rate
        return grad_input, None, None


class RateBp2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, beta):
        ctx.save_for_backward(out)
        return out
    
    @staticmethod
    def backward(ctx, grad_output):
        out, = ctx.saved_tensors
        T = out.shape[0]
        grad_input = grad_output * (out > 0).float()
        return grad_input[0], None, None

class FC_block_rate(nn.Module):
    def __init__(self, in_features, out_features, bias, activation, activation_args, dropout, dim_hook, label_features, fc_zero_init, train_mode):
        super(FC_block_rate, self).__init__()
        
        self.dropout = dropout
        self.fc = nn.Linear(in_features=in_features, out_features=out_features, bias=bias)
        if fc_zero_init:
            torch.zero_(self.fc.weight.data)
        if train_mode == 'FA':
            self.fc = FA_wrapper(module=self.fc, layer_type='fc', dim=self.fc.weight.shape)
            
        if activation == "rlif":
            self.lif = snntorch.RLeaky(beta=activation_args['beta'], threshold=activation_args['thr'], 
                                  spike_grad=None, #snntorch.surrogate.StraightThroughEstimator.apply,
                                      reset_mechanism='subtract', all_to_all=True, init_hidden=True,
                                      linear_features=out_features)
        elif activation == 'none':
            self.lif = nn.Identity()
        else:
            self.lif = snntorch.Leaky(beta=activation_args['beta'], threshold=activation_args['thr'],
                                 spike_grad=None, #snntorch.surrogate.StraightThroughEstimator.apply,
                                     reset_mechanism='subtract', init_hidden=True)
        self.act = RateBp().apply
        self.beta = activation_args['beta']
        self.T = activation_args['time_steps']
        if dropout != 0:
            self.drop = nn.Dropout(p=dropout)
        self.hook = TrainingHook(label_features=label_features, dim_hook=dim_hook, train_mode=train_mode)

    def forward(self, x, labels, y):
        if len(x.shape) == 2:
            if self.dropout != 0:
                x = self.drop(x)
            
            if isinstance(self.fc, FA_wrapper):
                x = self.fc(x)
            else:
                x = self.fc(x)
            if isinstance(self.lif, nn.Identity):
                x = self.lif(x)
            else:
                spike_out = []
                for t in range(self.T):
                    spike_out.append(self.lif(x))
                out = torch.stack(spike_out, dim=0)
                x = self.act(x, out, self.beta).mean(0)
                x = self.hook(x, labels, y)
        elif len(x.shape) == 3:
            spike_out = []
            for t in range(x.shape[1]):
                x_t = x[:,t,:]
                if self.dropout != 0:
                    x_t = self.drop(x_t)
                
                if isinstance(self.fc, FA_wrapper):
                    x_t = self.fc(x_t)
                else:
                    x_t = self.fc(x_t)
                x_t = self.lif(x_t)
                spike_out.append(x_t)
            out = torch.stack(spike_out, dim=0).permute(1,0,2)
            x = self.act(x, out, self.beta)
            x = self.hook(x, labels, y).sum(1)
        return x


class CNN_block_rate(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias, activation, activation_args, dim_hook, label_features, train_mode):
        super(CNN_block_rate, self).__init__()
        
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
        if train_mode == 'FA':
            self.conv = FA_wrapper(module=self.conv, layer_type='conv', dim=self.conv.weight.shape, stride=stride, padding=padding)
            
        if activation == "rlif":
            self.lif = snntorch.RLeaky(beta=activation_args['beta'], threshold=activation_args['thr'], 
                                  spike_grad=None, # snntorch.surrogate.StraightThroughEstimator.apply,
                                      reset_mechanism='subtract', all_to_all=True, init_hidden=True,
                                      conv2d_channels=out_channels, kernel_size=kernel_size)
        else:
            self.lif = snntorch.Leaky(beta=activation_args['beta'], threshold=activation_args['thr'], 
                                 spike_grad=None, #snntorch.surrogate.StraightThroughEstimator.apply,
                                     reset_mechanism='subtract', init_hidden=True)
        self.act = RateBp().apply
        self.beta = activation_args['beta']
        self.T = activation_args['time_steps']
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.indices = None
        self.hook = TrainingHook(label_features=label_features, dim_hook=dim_hook, train_mode=train_mode)

    def forward(self, x, labels, y):
        if len(x.shape) == 4:
            if isinstance(self.conv, FA_wrapper):
                x = self.conv(x)
            else:
                x = self.conv(x)
            
            spike_out = []
            for t in range(self.T):            
                spike_out.append(self.lif(x))
            out = torch.stack(spike_out, dim=0)
            x = self.act(x, out, self.beta).mean(0)
            x = self.hook(x, labels, y)
            x, self.indices = self.pool(x)
        elif len(x.shape) == 5:
            spike_out = []
            for t in range(x.shape[1]):
                x_t = x[:,t,:,:]
                if isinstance(self.conv, FA_wrapper):
                    x_t = self.conv(x_t)
                else:
                    x_t = self.conv(x_t)
                
                spike_out.append(self.lif(x_t))

            out = torch.stack(spike_out, dim=0).permute(1,0,2,3,4)
            x = self.act(x, out, self.beta)
            x = self.hook(x, labels, y)
            spike_out = []
            for t in range(x.shape[1]):
                x_t = x[:,t,:,:]
                x_t, self.indices = self.pool(x_t)
                spike_out.append(x_t)
            x = torch.stack(spike_out, dim=0).permute(1,0,2,3,4)
        return x

