from scipy import*
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

from main import rho, rhop

#==============================================================================================================  
#====================== FC Architecture - Binary Synapses - Full-precision activation =========================   
#==============================================================================================================  
 
 
class Network_fc_bin_W(nn.Module):
    pass

class Network_fc_bin_W_N(nn.Module):
    def __init__(self, args):

        super(Network_fc_bin_W_N, self).__init__()

            
        if args.device >= 0 and torch.cuda.is_available():
            self.device = torch.device("cuda:"+str(args.device))
            self.cuda = True
        else:
            self.device = torch.device("cpu")
            self.cuda = False
            
        self.T = args.T
        self.Kmax = args.Kmax
        self.beta = torch.tensor(args.beta)
        self.lambda_decay = args.lambda_decay
        self.batchSize = args.batchSize

        self.neuronMin = 0
        self.neuronMax = 1

        self.activationFun = args.activationFun
        self.epoch = 0
        # self.discrete = args.discrete
        self.W = nn.ModuleList(None)
        with torch.no_grad():
            for i in range(len(args.layersList)-1):
                self.W.extend([nn.Linear(args.layersList[i+1], args.layersList[i], bias = True)])

    def getState(self, states, args):
        bin_states = states.copy()
        for layer in range(len(states)-1):
            bin_states[layer] = torch.bernoulli(torch.clamp(states[layer] * 2, self.neuronMin, self.neuronMax))

        #we copy full-precision input data
        bin_states[-1] = states[-1]

        return bin_states


    def stepper(self, args, s, seq = None, target = None, beta = 0):
        pre_act = s.copy()
        bin_states = self.getState(s, args)

        #computing pre-activation for every layer weights + bias
        pre_act[0] = self.W[0](bin_states[1])
        pre_act[0] = rhop(s[0])*pre_act[0]
        if beta != 0:
            pre_act[0] = pre_act[0] + beta*(target-s[0])

        for layer in range(1, len(s)-1):
            #previous layer contribution: weights + bias
            pre_act[layer] =  self.W[layer](bin_states[layer+1])
            # next layer contribution
            pre_act[layer] += torch.mm(bin_states[layer-1], self.W[layer-1].weight)
            #multiply with Indicatrice(pre-activation)
            pre_act[layer] = rhop(s[layer])*pre_act[layer]

        #updating each accumulated pre-activation
        for layer in range(len(s)-1):
            #moving average filter for the pre_activations
            s[layer] =  (1-self.lambda_decay)*s[layer] + self.lambda_decay*pre_act[layer]
            #clamping on pre-activations
            s[layer] = s[layer].clamp(self.neuronMin, self.neuronMax)

        return s


    def forward(self, args, s, seq = None,  beta = 0, target = None, optim = 'ep', raster_plot=False, mem_plot=True):
        '''
        No support for BPTT yet
        '''
        T, Kmax = self.T, self.Kmax
        if raster_plot: 
            s_t = []
        if mem_plot:
            mem = torch.zeros((T if beta == 0 else Kmax, s[1].size(0), s[1].size(1)), device=s[1].device)
        with torch.no_grad():
            if beta == 0:
                for t in range(T):
                    s = self.stepper(args, s)
                    if raster_plot: s_t.append(s[1].view(-1))
                    if mem_plot: mem[t] = s[1]
            else:
                for t in range(Kmax):
                    s = self.stepper(args,s, target = target, beta = beta, seq = seq)
                    if raster_plot: s_t.append(s[1].view(-1))
                    if mem_plot: mem[t] = s[1]
        if raster_plot: 
            torch.save(torch.stack(s_t, dim=0), 'raster_free.pt' if beta==0 else 'raster_nudge.pt')
        if mem_plot:
            torch.save(mem, 'mem_free.pt' if beta==0 else 'mem_nudge.pt')
        return s


    def computeGradients(self, args, s, seq):
        batch_size = s[0].size(0)
        coef = 1/(self.beta*batch_size).float()  * 0.5
        gradW, gradBias, gradAlpha = [], [], []

        with torch.no_grad():
            for layer in range(len(s)-1):
                gradW.append( coef * (torch.mm(torch.transpose(s[layer], 0, 1), s[layer+1]) - torch.mm(torch.transpose(seq[layer], 0, 1), seq[layer+1])))
                gradBias.append( coef * (s[layer] -  seq[layer]).sum(0))
                gradAlpha.append(0.5 * coef * (torch.diag(torch.mm(s[layer], torch.mm(self.W[layer].weight, s[layer+1].T))).sum() - torch.diag(torch.mm(seq[layer], torch.mm(self.W[layer].weight, seq[layer+1].T))).sum()))

        return gradW, gradBias, gradAlpha
        

    def updateWeight(self, epoch, s, seq, args, lr, optim = 'ep'):

        gradW, gradBias, gradAlpha = self.computeGradients(args, s, seq)

        nb_changes = []
        with torch.no_grad():
            for i in range(len(s)-1):
                self.W[i].weight.data = self.W[i].weight.data + lr[i] * gradW[i].float()
                self.W[i].bias.data += lr[i] * gradBias[i]
        return nb_changes


    def initHidden(self, args, data, testing = False):
        state = []
        size = data.size(0)

        for layer in range(len(args.layersList)-1):
            state.append(torch.rand(size, args.layersList[layer], requires_grad = False))

        state.append(data.float())

        return state



class Network_fc_phase(Network_fc_bin_W_N):
    pass


class Network_fc_ttfs(Network_fc_bin_W_N):
    pass


class Network_fc_ce(Network_fc_bin_W_N):
    pass

def FirstToSpikeLoss(g_u, probabilities, target):
    pass

class Network_fc_fts(Network_fc_bin_W_N):
    pass

class Network_conv_bin_W(nn.Module):
    pass
#==============================================================================================================  
#===================== Conv Architecture - Binary Synapses - Binary activation ========================   
#==============================================================================================================  

class Network_conv_bin_W_N(nn.Module):
    pass




class Network_conv_ce(Network_conv_bin_W_N):
    pass





        
        
