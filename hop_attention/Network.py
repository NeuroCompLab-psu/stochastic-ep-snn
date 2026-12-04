from scipy import*
import torch
import torch.nn as nn
import torch.nn.functional as F
from main import rho, rhop
import math

#==============================================================================================================  
#====================== FC Architecture - Binary Synapses - Full-precision activation =========================   
#==============================================================================================================  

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


    def stepper(self, args, s, target = None, beta = 0):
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


    def forward(self, args, s, beta = 0, target = None, optim = 'ep'):
        '''
        No support for BPTT yet
        '''
        T, Kmax = self.T, self.Kmax
        if (optim == 'ep'):
            with torch.no_grad():
                if beta == 0:
                    for t in range(T):
                        s = self.stepper(args, s)

                else:
                    for t in range(Kmax):
                        s = self.stepper(args,s, target = target, beta = beta)
        
        elif (optim == 'bptt'):
            for t in range(T-Kmax):
                s = self.stepper(args, s)

            for i in range(len(s)):
                s[i] = s[i].detach()
                s[i].requires_grad = True
                
            for t in range(Kmax):
                s = self.stepper(args,s, target = target, beta = beta)
        return s


    def computeGradients(self, args, s, seq, beta):
        batch_size = s[0].size(0)
        coef = 1/(beta*batch_size).float()  * 0.5
        gradW, gradBias = [], []

        with torch.no_grad():
            for layer in range(len(s)-1):
                gradW.append( coef * (torch.mm(torch.transpose(s[layer], 0, 1), s[layer+1]) - 
                                      torch.mm(torch.transpose(seq[layer], 0, 1), seq[layer+1])))
                gradBias.append( coef * (s[layer] -  seq[layer]).sum(0))
                
        return gradW, gradBias
        

    def updateWeight(self, s, seq, args, beta):

        gradW, gradBias = self.computeGradients(args, s, seq, beta)

        nb_changes = []
        with torch.no_grad():
            for i in range(len(s)-1):
                if self.W[i].weight.grad is None:
                    self.W[i].weight.grad = torch.empty_like(gradW[i]).zero_()
                self.W[i].weight.grad.copy_(gradW[i].float().detach())  
                
                if self.W[i].bias.grad is None:
                    self.W[i].bias.grad = torch.empty_like(gradBias[i]).zero_()
                self.W[i].bias.grad.copy_(gradBias[i].float().detach())  
        return nb_changes


    def initHidden(self, args, data):
        state = []
        size = data.size(0)

        for layer in range(len(args.layersList)-1):
            state.append(torch.rand(size, args.layersList[layer], requires_grad = False))

        state.append(data.float())

        return state


class Network_fc_CRN(nn.Module):

    def __init__(self, args):

        super(Network_fc_CRN, self).__init__()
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

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(torch.randint(0, 2**31-1, (1,), device=self.device).item())
        self._init_state = self.gen.get_state()
        self._gen_reset_state = True
       

    @torch.no_grad()
    def presample_uniforms_for_sequence(self, state_shapes, T):
        """
        state_shapes: list of shapes matching your 'states' tensors per layer,
                    e.g., [ (B,C1,H1,W1), (B,C2,H2,W2), ..., (B, Cin,H,W) ]
                    The last entry is the input layer (no spikes) and is skipped.
        Returns: uniforms[L] with shape (T, *state_shapes[L]) for L in [0..n-2]
        """
        
        if self._gen_reset_state:
            self.gen.set_state(self._init_state)
        n_layers = len(state_shapes)
        uniforms = []
        for L in range(n_layers - 1):
            shape = (T, *state_shapes[L])
            uniforms.append(torch.rand(shape, device=self.device, generator=self.gen))
        return uniforms  # list length n_layers-1

    def getState(self, states, args, beta, t):
        bin_states = states.copy()
        # if self.crn:
        uniforms_t = [u[t] for u in self.crn["free"]] if beta == 0 else [u[t] for u in self.crn["nudge"]]
 
        for layer in range(len(states)-1):
            prob = torch.clamp(states[layer] * 1, self.neuronMin, self.neuronMax)
            # CRN: threshold against pre-sampled uniforms (no bernoulli())
            u = uniforms_t[layer]  # same shape as prob
            spikes = (prob > u).to(states[layer].dtype)
            
            # if self.crn:
            # else:
            #     bin_states[layer] = torch.bernoulli(torch.clamp(states[layer]* 1, self.neuronMin, self.neuronMax))
            bin_states[layer] = spikes
        #we copy full-precision input data
        bin_states[-1] = states[-1]

        return bin_states


    def stepper(self, args, s, t, target = None, beta = 0):
        pre_act = s.copy()
        bin_states = self.getState(s, args, beta, t)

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


    def forward(self, args, s, beta = 0, target = None, optim = 'ep'):
        '''
        No support for BPTT yet
        '''
        T, Kmax = self.T, self.Kmax
        with torch.no_grad():
            if beta == 0:
                for t in range(T):
                    s = self.stepper(args, s, t)
            else:
                for t in range(Kmax):
                    s = self.stepper(args, s, t, target = target, beta = beta)
        return s

    def computeGradients(self, args, s, seq, beta):
        batch_size = s[0].size(0)
        coef = 1/(beta*batch_size).float()  * 0.5
        gradW, gradBias = [], []

        with torch.no_grad():
            for layer in range(len(s)-1):
                gradW.append( coef * (torch.mm(torch.transpose(s[layer], 0, 1), s[layer+1]) - torch.mm(torch.transpose(seq[layer], 0, 1), seq[layer+1])))
                gradBias.append( coef * (s[layer] -  seq[layer]).sum(0))
                
        return gradW, gradBias
        

    def updateWeight(self, s, seq, args, beta):

        gradW, gradBias = self.computeGradients(args, s, seq, beta)

        nb_changes = []
        with torch.no_grad():
            for i in range(len(s)-1):
                if self.W[i].weight.grad is None:
                    self.W[i].weight.grad = torch.empty_like(gradW[i]).zero_()
                self.W[i].weight.grad.copy_(gradW[i].float().detach())  
                
                if self.W[i].bias.grad is None:
                    self.W[i].bias.grad = torch.empty_like(gradBias[i]).zero_()
                self.W[i].bias.grad.copy_(gradBias[i].float().detach())  
        return nb_changes


    def initHidden(self, args, data):
        '''
        Init the state of the network
        State if a dict, each layer is state["S_layer"]
        Xdata is the the last element of the dict
        '''
        state = []
        size = data.size(0)

        for layer in range(len(args.layersList)-1):
            state.append(torch.rand(size, args.layersList[layer], requires_grad = False))

        state.append(data.float())

        
        
        U_free = []
        for state_l in state:
            shape = (self.T, *state_l.shape)  # (T, B, ...)
            U_free.append(torch.rand(shape, device=self.device, generator=self.gen))

        # Reuse SAME uniforms for +β and −β (CRN)
        U_nudge = [u[:self.Kmax] for u in U_free]

        # Stash for later use in your phase loops
        self.crn = {
            "free": U_free,
            "nudge": U_nudge,
        }
        return state


 

#==============================================================================================================  
#===================== Conv Architecture - Binary Synapses - Binary activation ========================   
#==============================================================================================================  


class AverageUnpool2d(nn.Module):
    def __init__(
        self, kernel_size, stride = None, padding = 0, mode="repeat",
    ):
        super().__init__()
        
        def _pair(x):
            if isinstance(x, tuple):
                return x
            return (x, x)

        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride if stride is not None else kernel_size)
        self.padding = _pair(padding)
        if mode not in ("repeat", "normalized"):
            raise ValueError("mode must be 'repeat' or 'normalized'")
        self.mode = mode

    def forward(self, input, output_size=None):
        """
        input: (N, C, H, W) pooled tensor
        output_size: optional (H_out, W_out) to force exact spatial size
        """
        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding

        if self.mode == "repeat":
            # nearest neighbor upsampling == repeat each value into a kxk block
            scale = self.stride
            # y = F.interpolate(input, scale_factor=scale, mode="nearest")
            output_size = output_size[2:]
            y = F.interpolate(input, size=output_size,  mode="nearest") / 8
            

            # Optional crop to exact output_size (useful if you precomputed it)
            # if output_size is not None:
            #     H, W = output_size[-2], output_size[-1]
            #     print(y.shape)
            #     y = y[..., :H, :W]
            # print(y.shape)
            return y

        else:  # mode == "normalized"
            # Distribute via conv_transpose2d and divide by overlap counts
            N, C, H, W = input.shape
            weight = torch.ones(C, 1, kH, kW, device=input.device, dtype=input.dtype)
            y = F.conv_transpose2d(
                input, weight, bias=None, stride=(sH, sW),
                padding=(pH, pW), groups=C
            )
            # Build an overlap-count map with the same op applied to ones
            ones = torch.ones_like(input)
            count = F.conv_transpose2d(
                ones, weight, bias=None, stride=(sH, sW),
                padding=(pH, pW), groups=C
            )
            # Avoid divide-by-zero (shouldn't happen, but be safe)
            y = y / torch.clamp(count, min=1.0)

            if output_size is not None:
                y = y[..., :output_size[-2], :output_size[-1]]
            return y

class Network_conv_bin_W_N(nn.Module):

    def __init__(self, args):

        super(Network_conv_bin_W_N, self).__init__()
        if args.device >= 0 and torch.cuda.is_available():
            self.device = torch.device("cuda:"+str(args.device))
            self.cuda = True
        else:
            self.device = torch.device("cpu")
            self.cuda = False

        self.T = args.T
        self.Kmax = args.Kmax
        self.beta = torch.tensor(args.beta)
        self.batchSize = args.batchSize
        
        self.neuronMin = 0
        self.neuronMax = 1
            
        self.activationFun = args.activationFun
        self.epoch = 0

        self.kernelSize = args.kernelSize
        self.Fpool = args.Fpool
        self.convList = args.convList
        self.layersList = args.layersList
        
        self.n_cp = len(args.convList) - 1
        self.n_classifier = len(args.layersList)
        
        P = args.padding

        self.P = args.padding

        self.conv = nn.ModuleList([])
        self.fc = nn.ModuleList([])  

        if args.dataset == "mnist":
            input_size = 28
        elif args.dataset == "cifar10":
            input_size = 32
        elif args.dataset == "dvsgesture":
            input_size = 32
        self.size_convpool_tab = [input_size] 
        self.size_conv_tab = [input_size]

        with torch.no_grad():
            for i in range(self.n_cp):
                self.conv.append(nn.Conv2d(args.convList[i + 1], args.convList[i], args.kernelSize, padding = P))
                torch.nn.init.zeros_(self.conv[-1].bias)
                self.size_conv_tab.append(int((self.size_convpool_tab[i] + 2*P - args.kernelSize)/1 + 1 ))

                self.size_convpool_tab.append(int((self.size_conv_tab[-1]-args.Fpool+2*0)/args.Fpool)+1)
        
        self.pool = nn.MaxPool2d(args.Fpool, stride = args.Fpool, return_indices = True)	        
        self.unpool = nn.MaxUnpool2d(args.Fpool, stride = args.Fpool)    

        self.size_convpool_tab.reverse()
        self.size_conv_tab.reverse()
        
        
        self.nconv = len(self.size_convpool_tab) - 1

        self.layersList.append(args.convList[0]*self.size_convpool_tab[0]**2)

        self.nc = len(self.layersList) - 1

        with torch.no_grad():
            for i in range(self.n_classifier):
                self.fc.append(nn.Linear(self.layersList[i + 1], self.layersList[i]))
                torch.nn.init.zeros_(self.fc[-1].bias)


    def getState(self, states, args):
        bin_states = states.copy()

 
        for layer in range(len(states)-1):
            bin_states[layer] = torch.bernoulli(torch.clamp(states[layer] * 1, self.neuronMin, self.neuronMax))

        #we copy full-precision input data
        bin_states[-1] = states[-1]

        return bin_states


    def stepper(self, args, data, s, inds, target = None, beta = 0, pred = None):
        pre_act = s.copy()

        bin_states = self.getState(s, args)
        
        #CLASSIFIER PART
        #last classifier layer
        pre_act[0] = self.fc[0](bin_states[1].view(bin_states[1].size(0), -1))
        # pre_act[0] = rhop(s[0])*pre_act[0]
        
        if beta != 0:
            pre_act[0] = pre_act[0] + beta*(target*self.neuronMax-pred)
            # pre_act[0] = pre_act[0] + beta*(target - s[0])
        
        #middle classifier layer
        for layer in range(1, len(self.layersList) - 1):
            pre_act[layer] =  self.fc[layer](bin_states[layer+1].view(bin_states[layer+1].size(0), -1))
            pre_act[layer] += torch.mm(bin_states[layer-1], self.fc[layer-1].weight)
            # pre_act[layer] = rhop(s[layer])*pre_act[layer]

        #CONVOLUTIONAL PART
        #last conv layer
        s_pool, ind = self.pool(self.conv[0](bin_states[self.nc + 1]))
        inds[self.nc] = ind
        pre_act[self.nc] = s_pool 
        pre_act[self.nc] += torch.mm(bin_states[self.nc - 1], self.fc[-1].weight).view(s[self.nc].size())
        # pre_act[self.nc] = rhop(s[self.nc])*pre_act[self.nc]

        del s_pool, ind
        
        #middle layers
        for i in range(1, self.nconv - 1):	
            s_pool, ind = self.pool(self.conv[i](bin_states[self.nc + i + 1]))
            inds[self.nc + i] = ind
            
            if inds[self.nc + i - 1] is not None:      

                output_size = [s[self.nc + i - 1].size(0), s[self.nc + i - 1].size(1), self.size_conv_tab[i - 1], self.size_conv_tab[i - 1]]
                                                            
                s_unpool = F.conv_transpose2d(self.unpool(bin_states[self.nc + i - 1], inds[self.nc + i - 1], output_size = output_size), 
                                                weight = self.conv[i - 1].weight, padding = self.P)                                                

            pre_act[self.nc+i] = s_pool 
            pre_act[self.nc+i] += s_unpool
            
            # pre_act[self.nc+i] = rhop(s[self.nc+i])*pre_act[self.nc+i] 

            del s_pool, s_unpool, ind, output_size
            
        #first conv layer
        s_pool, ind = self.pool(self.conv[-1](data))
        inds[-1] = ind
        if inds[-2] is not None:
            output_size = [s[-2].size(0), s[-2].size(1), self.size_conv_tab[-3], self.size_conv_tab[-3]]
            s_unpool = F.conv_transpose2d(self.unpool(bin_states[-2], inds[-2], output_size = output_size), weight = self.conv[-2].weight, padding = self.P)
        pre_act[-1] = s_pool 
        pre_act[-1] += s_unpool
        # pre_act[-1] = rhop(s[-1])*pre_act[-1] 
        del s_pool, s_unpool, ind, output_size
        
        
        for layer in range(len(s)):
            s[layer] = (1-args.lambda_decay)*s[layer] + args.lambda_decay*pre_act[layer]   
            s[layer] = s[layer].clamp(self.neuronMin, self.neuronMax)
        
        del pre_act, bin_states
        
        return s, inds


    def forward(self, args, s, data, inds, seq = None, target = None, beta = 0, optim = 'ep', pred = None):

        T, Kmax = self.T, self.Kmax

        with torch.no_grad():
            if beta == 0:
                # splot = [{'mean':[], 'std':[]} for _ in range(len(s))]
                for t in range(T):
                    s, inds = self.stepper(args, data, s, inds)
                #     for i in range(len(s)):
                #         splot[i]['mean'].append(s[i].mean().cpu().numpy())
                #         splot[i]['std'].append(s[i].std().cpu().numpy())
                # plot_means_stds(splot, layer_labels=[f"L{i}" for i in range(len(s))], x=list(range(T)), 
                #                 fname='cifar10_free_phase.png', ylabel="Activation")
                    
                        
            else:
                # splot = [{'mean':[], 'std':[]} for _ in range(len(s))]
                for t in range(Kmax):
                    s, inds = self.stepper(args, data, s, inds, target = target, beta = beta, pred = pred)
                #     for i in range(len(s)):
                #         splot[i]['mean'].append(s[i].mean().cpu().numpy())
                #         splot[i]['std'].append(s[i].std().cpu().numpy())
                # plot_means_stds(splot, layer_labels=[f"L{i}" for i in range(len(s))], x=list(range(Kmax)), 
                #                 fname='cifar10_nudge_phase.png', ylabel="Activation")
                # exit()
        return s, inds  


    def computeGradients(self, args, s, seq, inds, indseq, data, beta):
        
        batch_size = s[0].size(0)
        coef = 1./float((beta*batch_size))
        gradfc, gradfc_bias = [], []
        gradconv, gradconv_bias = [], []
        gradAlpha_fc, gradAlpha_conv = [], []
               
        #CLASSIFIER       
        for i in range(self.nc-1):
            gradfc.append(coef*(torch.mm(torch.transpose(s[i].view(seq[i].size(0),-1), 0, 1), s[i + 1].view(seq[i].size(0),-1)) - torch.mm(torch.transpose(seq[i].view(seq[i].size(0),-1), 0, 1), seq[i + 1].view(seq[i].size(0),-1))))          
            gradfc_bias.append(coef*(s[i] - seq[i]).sum(0)) 

        gradfc.append(coef*(torch.mm(torch.transpose(s[self.nc - 1], 0, 1), s[self.nc].view(s[self.nc].size(0), -1)) - torch.mm(torch.transpose(seq[self.nc - 1], 0, 1), seq[self.nc].view(seq[self.nc].size(0), -1))))   
        gradfc_bias.append(coef*(s[self.nc - 1] - seq[self.nc - 1]).sum(0))
                                                                 
        #CONVOLUTIONAL
        for i in range(self.nconv-1):
            output_size = [s[self.nc + i].size(0), s[self.nc + i].size(1), self.size_conv_tab[i], self.size_conv_tab[i]]                                            

            gradconv.append(coef*(F.conv2d(s[self.nc + i + 1].permute(1, 0, 2, 3), self.unpool(s[self.nc + i], inds[self.nc + i], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)
                            - F.conv2d(seq[self.nc + i + 1].permute(1, 0, 2, 3), self.unpool(seq[self.nc + i], indseq[self.nc + i], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)).permute(1, 0, 2, 3))
            gradconv_bias.append(coef*(self.unpool(s[self.nc + i], inds[self.nc + i], output_size = output_size) - self.unpool(seq[self.nc + i], indseq[self.nc + i], output_size = output_size)).permute(1, 0, 2, 3).contiguous().view(s[self.nc + i].size(1), -1).sum(1))
          
        output_size = [s[-1].size(0), s[-1].size(1), self.size_conv_tab[-2], self.size_conv_tab[-2]]

        gradconv.append(coef*(F.conv2d(data.permute(1, 0, 2, 3), self.unpool(s[-1], inds[-1], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)
                        - F.conv2d(data.permute(1, 0, 2, 3), self.unpool(seq[-1], indseq[-1], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)).permute(1, 0, 2, 3))
        gradconv_bias.append(coef*(self.unpool(s[-1], inds[-1], output_size = output_size) - self.unpool(seq[-1], indseq[-1], output_size = output_size)).permute(1, 0, 2, 3).contiguous().view(s[-1].size(1), -1).sum(1))

        return gradfc, gradfc_bias, gradconv, gradconv_bias


    def updateWeight(self, s, seq, inds, indseq, args, data, beta, optim = 'ep'):
        
        with torch.no_grad():
            gradfc, gradfc_bias, gradconv, gradconv_bias = self.computeGradients(args, s, seq, inds, indseq, data, beta)
            nb_changes_fc, nb_changes_conv  = [], []
        
            for i in range(self.nc): 
                if self.fc[i].weight.grad is None:
                    self.fc[i].weight.grad = torch.empty_like(gradfc[i]).zero_()
                self.fc[i].weight.grad.copy_(gradfc[i].float().detach())  
                if self.fc[i].bias.grad is None:
                    self.fc[i].bias.grad = torch.empty_like(gradfc_bias[i]).zero_()
                self.fc[i].bias.grad.copy_(gradfc_bias[i].float().detach())  
            for i in range(self.nconv):
                if self.conv[i].weight.grad is None:
                    self.conv[i].weight.grad = torch.empty_like(gradconv[i]).zero_()
                self.conv[i].weight.grad.copy_(gradconv[i].float().detach())  
                if self.conv[i].bias.grad is None:
                    self.conv[i].bias.grad = torch.empty_like(gradconv_bias[i]).zero_()
                self.conv[i].bias.grad.copy_(gradconv_bias[i].float().detach())  
        return nb_changes_fc, nb_changes_conv


    def initHidden(self, args, data, testing = False):
        '''
        Init the state of the network
        State if a dict, each layer is state["S_layer"]
        Xdata is the the last element of the dict
        '''
        s, inds = [], []
        size = data.size(0)
       
        for layer in range(self.nc):
            s.append(torch.zeros(size, args.layersList[layer], requires_grad = False))
            inds.append(None)
            
        for layer in range(self.nconv):
            s.append(torch.zeros(size, self.convList[layer], self.size_convpool_tab[layer], self.size_convpool_tab[layer], requires_grad = False))
            inds.append(None)

        return s, inds


class Network_conv_CRN(nn.Module):

    def __init__(self, args):

        super(Network_conv_CRN, self).__init__()
        if args.device >= 0 and torch.cuda.is_available():
            self.device = torch.device("cuda:"+str(args.device))
            self.cuda = True
        else:
            self.device = torch.device("cpu")
            self.cuda = False

        self.T = args.T
        self.Kmax = args.Kmax
        self.beta = torch.tensor(args.beta)
        self.batchSize = args.batchSize
        
        self.neuronMin = 0
        self.neuronMax = 1
            
        self.activationFun = args.activationFun
        self.epoch = 0

        self.kernelSize = args.kernelSize
        self.Fpool = args.Fpool
        self.convList = args.convList
        self.layersList = args.layersList
        
        self.n_cp = len(args.convList) - 1
        self.n_classifier = len(args.layersList)
        self.dataset = args.dataset
        
        P = args.padding

        self.P = args.padding

        self.conv = nn.ModuleList([])
        self.fc = nn.ModuleList([])  

        if args.dataset == "mnist":
            input_size = 28
        elif args.dataset == "cifar10":
            input_size = 32
        elif args.dataset == "dvsgesture":
            input_size = 32
        self.size_convpool_tab = [input_size] 
        self.size_conv_tab = [input_size]

        with torch.no_grad():
            for i in range(self.n_cp):
                self.conv.append(nn.Conv2d(args.convList[i + 1], args.convList[i], args.kernelSize, padding = P))
                # nn.init.kaiming_normal_(self.conv[-1].weight, mode='fan_in', nonlinearity='relu')
                # if self.conv[-1].bias is not None:
                #     nn.init.zeros_(self.conv[-1].bias)
                self.size_conv_tab.append(int((self.size_convpool_tab[i] + 2*P - args.kernelSize)/1 + 1 ))

                self.size_convpool_tab.append(int((self.size_conv_tab[-1]-args.Fpool+2*0)/args.Fpool)+1)
        
        self.pool = nn.MaxPool2d(args.Fpool, stride = args.Fpool, return_indices = True)	        
        self.unpool = nn.MaxUnpool2d(args.Fpool, stride = args.Fpool)    

        self.size_convpool_tab.reverse()
        self.size_conv_tab.reverse()

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(torch.randint(0, 2**31-1, (1,), device=self.device).item())
        self._init_state = self.gen.get_state()
        self._gen_reset_state = True
        self.nconv = len(self.size_convpool_tab) - 1

        self.layersList.append(args.convList[0]*self.size_convpool_tab[0]**2)

        self.nc = len(self.layersList) - 1

        with torch.no_grad():
            for i in range(self.n_classifier):
                self.fc.append(nn.Linear(self.layersList[i + 1], self.layersList[i]))
                # torch.nn.init.zeros_(self.fc[-1].bias)
                # nn.init.xavier_uniform_(self.conv[-1].weight, gain=1.0)
                # if self.conv[-1].bias is not None:
                #     nn.init.zeros_(self.conv[-1].bias)

    @torch.no_grad()
    def presample_uniforms_for_sequence(self, state_shapes, T):
        """
        state_shapes: list of shapes matching your 'states' tensors per layer,
                    e.g., [ (B,C1,H1,W1), (B,C2,H2,W2), ..., (B, Cin,H,W) ]
                    The last entry is the input layer (no spikes) and is skipped.
        Returns: uniforms[L] with shape (T, *state_shapes[L]) for L in [0..n-2]
        """
        
        if self._gen_reset_state:
            self.gen.set_state(self._init_state)
        n_layers = len(state_shapes)
        uniforms = []
        for L in range(n_layers - 1):
            shape = (T, *state_shapes[L])
            uniforms.append(torch.rand(shape, device=self.device, generator=self.gen))
        return uniforms  # list length n_layers-1

    def getState(self, states, args, beta, t):
        bin_states = states.copy()
        # if self.crn:
        uniforms_t = [u[t] for u in self.crn["free"]] if beta == 0 else [u[t] for u in self.crn["nudge"]]
 
        for layer in range(len(states)-1):
            prob = torch.clamp(states[layer] * 1, self.neuronMin, self.neuronMax)
            # CRN: threshold against pre-sampled uniforms (no bernoulli())
            u = uniforms_t[layer]  # same shape as prob
            spikes = (prob > u).to(states[layer].dtype)
            
            # if self.crn:
            # else:
            #     bin_states[layer] = torch.bernoulli(torch.clamp(states[layer]* 1, self.neuronMin, self.neuronMax))
            bin_states[layer] = spikes
        #we copy full-precision input data
        # bin_states[-1] = states[-1]

        return bin_states


    def stepper(self, args, data, s, inds, t, target = None, beta = 0, pred = None):
        pre_act = s.copy()
        bin_states = self.getState(s, args, beta, t)

        #last classifier layer
        pre_act[0] = self.fc[0](bin_states[1].view(bin_states[1].size(0), -1))
        pre_act[0] = rhop(s[0])*pre_act[0]
        if beta != 0:
            # pre_act[0] = pre_act[0] + beta*(target*self.neuronMax-pred)
            pre_act[0] = pre_act[0] + beta*(target - s[0])
        
        #middle classifier layer
        for layer in range(1, len(self.layersList) - 1):
            pre_act[layer] =  self.fc[layer](bin_states[layer+1].view(bin_states[layer+1].size(0), -1))
            pre_act[layer] += torch.mm(bin_states[layer-1], self.fc[layer-1].weight)
            pre_act[layer] = rhop(s[layer])*pre_act[layer]

        #CONVOLUTIONAL PART
        #last conv layer
        s_pool, ind = self.pool(self.conv[0](bin_states[self.nc + 1]))
        inds[self.nc] = ind
        pre_act[self.nc] = s_pool 
        pre_act[self.nc] += torch.mm(bin_states[self.nc - 1], self.fc[-1].weight).view(s[self.nc].size())
        pre_act[self.nc] = rhop(s[self.nc])*pre_act[self.nc]

        del s_pool, ind
        
        #middle layers
        for i in range(1, self.nconv - 1):	
            s_pool, ind = self.pool(self.conv[i](bin_states[self.nc + i + 1]))
            inds[self.nc + i] = ind
            
            if inds[self.nc + i - 1] is not None:      

                output_size = [s[self.nc + i - 1].size(0), s[self.nc + i - 1].size(1), self.size_conv_tab[i - 1], self.size_conv_tab[i - 1]]
                                                            
                s_unpool = F.conv_transpose2d(self.unpool(bin_states[self.nc + i - 1], inds[self.nc + i - 1], output_size = output_size), 
                                                weight = self.conv[i - 1].weight, padding = self.P)                                                
                                                                                                                                                               
            pre_act[self.nc+i] = s_pool 
            pre_act[self.nc+i] += s_unpool
            pre_act[self.nc+i] = rhop(s[self.nc+i])*pre_act[self.nc+i] 

            del s_pool, s_unpool, ind, output_size
            
        #first conv layer
        s_pool, ind = self.pool(self.conv[-1](data))
        inds[-1] = ind
        if inds[-2] is not None:
            output_size = [s[-2].size(0), s[-2].size(1), self.size_conv_tab[-3], self.size_conv_tab[-3]]
            s_unpool = F.conv_transpose2d(self.unpool(bin_states[-2], inds[-2], output_size = output_size), weight = self.conv[-2].weight, padding = self.P)
        pre_act[-1] = s_pool 
        pre_act[-1] += s_unpool
        pre_act[-1] = rhop(s[-1])*pre_act[-1] 
        del s_pool, s_unpool, ind, output_size
        
        
        for layer in range(len(s)):
            s[layer] = (1-args.lambda_decay)*s[layer] + args.lambda_decay*pre_act[layer]   
            s[layer] = s[layer].clamp(self.neuronMin, self.neuronMax)
        
        del pre_act, bin_states
        
        return s, inds


    def forward(self, args, s, data, inds, seq = None, target = None, beta = 0, optim = 'ep', pred = None):

        T, Kmax = self.T, self.Kmax

        if (optim == 'ep'):
            with torch.no_grad():
                if beta == 0:
                    for t in range(T):
                        s, inds = self.stepper(args, data, s, inds, t)

                else:
                    for t in range(Kmax):
                        s, inds = self.stepper(args, data, s, inds, t, target = target, beta = beta, pred = pred)
        
        elif (optim == 'bptt'):
            for t in range(T-Kmax):
                s, inds = self.stepper(args, data, s, inds, t)

            for i in range(len(s)):
                s[i] = s[i].detach()
                s[i].requires_grad = True
                
            for t in range(Kmax):
                s, inds = self.stepper(args, data, s, inds, t)
        return s, inds


    def computeGradients(self, args, s, seq, inds, indseq, data, beta):
        
        batch_size = s[0].size(0)
        coef = 1./float((beta*batch_size))
        gradfc, gradfc_bias = [], []
        gradconv, gradconv_bias = [], []
        gradAlpha_fc, gradAlpha_conv = [], []
               
        #CLASSIFIER       
        for i in range(self.nc-1):
            gradfc.append(coef*(torch.mm(torch.transpose(s[i].view(seq[i].size(0),-1), 0, 1), s[i + 1].view(seq[i].size(0),-1)) - torch.mm(torch.transpose(seq[i].view(seq[i].size(0),-1), 0, 1), seq[i + 1].view(seq[i].size(0),-1))))          
            gradfc_bias.append(coef*(s[i] - seq[i]).sum(0)) 

        gradfc.append(coef*(torch.mm(torch.transpose(s[self.nc - 1], 0, 1), s[self.nc].view(s[self.nc].size(0), -1)) - torch.mm(torch.transpose(seq[self.nc - 1], 0, 1), seq[self.nc].view(seq[self.nc].size(0), -1))))   
        gradfc_bias.append(coef*(s[self.nc - 1] - seq[self.nc - 1]).sum(0))
                                                                 
        #CONVOLUTIONAL
        for i in range(self.nconv-1):
            output_size = [s[self.nc + i].size(0), s[self.nc + i].size(1), self.size_conv_tab[i], self.size_conv_tab[i]]                                            

            gradconv.append(coef*(F.conv2d(s[self.nc + i + 1].permute(1, 0, 2, 3), self.unpool(s[self.nc + i], inds[self.nc + i], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)
                            - F.conv2d(seq[self.nc + i + 1].permute(1, 0, 2, 3), self.unpool(seq[self.nc + i], indseq[self.nc + i], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)).permute(1, 0, 2, 3))
            gradconv_bias.append(coef*(self.unpool(s[self.nc + i], inds[self.nc + i], output_size = output_size) - self.unpool(seq[self.nc + i], indseq[self.nc + i], output_size = output_size)).permute(1, 0, 2, 3).contiguous().view(s[self.nc + i].size(1), -1).sum(1))
          
        output_size = [s[-1].size(0), s[-1].size(1), self.size_conv_tab[-2], self.size_conv_tab[-2]]

        gradconv.append(coef*(F.conv2d(data.permute(1, 0, 2, 3), self.unpool(s[-1], inds[-1], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)
                        - F.conv2d(data.permute(1, 0, 2, 3), self.unpool(seq[-1], indseq[-1], output_size = output_size).permute(1, 0, 2, 3), padding = self.P)).permute(1, 0, 2, 3))
        gradconv_bias.append(coef*(self.unpool(s[-1], inds[-1], output_size = output_size) - self.unpool(seq[-1], indseq[-1], output_size = output_size)).permute(1, 0, 2, 3).contiguous().view(s[-1].size(1), -1).sum(1))

        return gradfc, gradfc_bias, gradconv, gradconv_bias


    def updateWeight(self, s, seq, inds, indseq, args, data, beta, optim = 'ep'):
        gradfc, gradfc_bias, gradconv, gradconv_bias = self.computeGradients(args, s, seq, inds, indseq, data, beta)
        nb_changes_fc, nb_changes_conv  = [], []
    
        for i in range(self.nc): 
            if self.fc[i].weight.grad is None:
                self.fc[i].weight.grad = torch.empty_like(gradfc[i]).zero_()
            self.fc[i].weight.grad.copy_(gradfc[i].float().detach())  
            if self.fc[i].bias.grad is None:
                self.fc[i].bias.grad = torch.empty_like(gradfc_bias[i]).zero_()
            self.fc[i].bias.grad.copy_(gradfc_bias[i].float().detach())  
        for i in range(self.nconv):
            if self.conv[i].weight.grad is None:
                self.conv[i].weight.grad = torch.empty_like(gradconv[i]).zero_()
            self.conv[i].weight.grad.copy_(gradconv[i].float().detach())  
            if self.conv[i].bias.grad is None:
                self.conv[i].bias.grad = torch.empty_like(gradconv_bias[i]).zero_()
            self.conv[i].bias.grad.copy_(gradconv_bias[i].float().detach())  
        return nb_changes_fc, nb_changes_conv


    def initHidden(self, args, data, testing = False):
        '''
        Init the state of the network
        State if a dict, each layer is state["S_layer"]
        Xdata is the the last element of the dict
        '''
        s, inds = [], []
        size = data.size(0)
       
        for layer in range(self.nc):
            s.append(torch.zeros(size, args.layersList[layer], requires_grad = False))
            inds.append(None)
            
        for layer in range(self.nconv):
            s.append(torch.zeros(size, self.convList[layer], self.size_convpool_tab[layer], self.size_convpool_tab[layer], requires_grad = False))
            inds.append(None)

        
        
        U_free = []
        for state_l in s:
            shape = (self.T, *state_l.shape)  # (T, B, ...)
            U_free.append(torch.rand(shape, device=self.device, generator=self.gen))

        # Reuse SAME uniforms for +β and −β (CRN)
        U_nudge = [u[:self.Kmax] for u in U_free]

        # Stash for later use in your phase loops
        self.crn = {
            "free": U_free,
            "nudge": U_nudge,
        }
        return s, inds





class Network_Attention_CRN(nn.Module):

    def __init__(self, args):

        super(Network_Attention_CRN, self).__init__()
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
        self.seq_len = args.seq_len

        self.activationFun = args.activationFun
        self.epoch = 0
        # self.discrete = args.discrete
        self.W = nn.ModuleList(None)
        with torch.no_grad():
            for i in range(len(args.layersList)-1):
                if i == len(args.layersList)-2:
                    self.W.extend([nn.Linear(args.layersList[i+1], args.layersList[i], bias = False)])
                elif i == len(args.layersList)-3:
                    self.W.extend([nn.Linear(args.layersList[i+1] * self.seq_len, args.layersList[i], bias = True)])
                else:
                    self.W.extend([nn.Linear(args.layersList[i+1], args.layersList[i], bias = True)])
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(torch.randint(0, 2**31-1, (1,), device=self.device).item())
        self._init_state = self.gen.get_state()
        self._gen_reset_state = True
        
    @torch.no_grad()
    def presample_uniforms_for_sequence(self, state_shapes, T):
        """
        state_shapes: list of shapes matching your 'states' tensors per layer,
                    e.g., [ (B,C1,H1,W1), (B,C2,H2,W2), ..., (B, Cin,H,W) ]
                    The last entry is the input layer (no spikes) and is skipped.
        Returns: uniforms[L] with shape (T, *state_shapes[L]) for L in [0..n-2]
        """
        
        if self._gen_reset_state:
            self.gen.set_state(self._init_state)
        n_layers = len(state_shapes)
        uniforms = []
        for L in range(n_layers - 1):
            shape = (T, *state_shapes[L])
            uniforms.append(torch.rand(shape, device=self.device, generator=self.gen))
        return uniforms  # list length n_layers-1

    def getState(self, states, args, beta, t):
        bin_states = states.copy()
        uniforms_t = [u[t] for u in self.crn["free"]] if beta == 0 else [u[t] for u in self.crn["nudge"]]
        for layer in range(len(states)-1):
            prob = torch.clamp(states[layer], self.neuronMin, self.neuronMax)
            u = uniforms_t[layer]  # same shape as prob
            spikes = (prob > u).to(states[layer].dtype)
            bin_states[layer] = spikes # torch.bernoulli(prob)
        bin_states[-1] = states[-1]
        return bin_states


    def stepper(self, args, s, t, target = None, beta = 0):
        pre_act = s.copy()
        bin_states = self.getState(s, args, beta, t)
        mbs = s[0].size(0)
        #computing pre-activation for every layer weights + bias
        pre_act[0] = self.W[0](bin_states[1].reshape(mbs, -1))
        pre_act[0] = rhop(s[0])*pre_act[0]
        if beta != 0:
            
            eps = 1e-15
            y_pred = torch.softmax(s[0], dim=-1)
            # 2. Manual BCE Loss
            eps = 1e-15
            N = s[0].numel()
            bce_losss = (target - y_pred) / (y_pred * (1 - y_pred + eps) * N)
            mse_loss = (target - s[0]) 
            pre_act[0] = pre_act[0] + beta* mse_loss
        for layer in range(1, len(s)-2):
            #previous layer contribution: weights + bias
            pre_act[layer] =  self.W[layer](bin_states[layer+1].reshape(mbs, -1))
            pre_act[layer] += torch.mm(bin_states[layer-1], self.W[layer-1].weight)
            pre_act[layer] = rhop(s[layer])*pre_act[layer]
            
        query = self.W[-1](s[-1]) + torch.mm(bin_states[-3], self.W[-2].weight).reshape(s[-1].shape)
        key = s[-1]
        value = s[-1]
        scale = 1. / math.sqrt(s[-1].size(-1))
        qk_val = torch.softmax(scale * torch.bmm(query, torch.transpose(key, 1, 2)), dim=-1)
        attention_output = torch.bmm(qk_val, value)
        # pre_act[-2] = self.W[-1](s[-1]) + torch.mm(bin_states[-3], self.W[-2].weight).reshape(s[-1].shape)
        pre_act[-2] = attention_output
        
        #updating each accumulated pre-activation
        for layer in range(len(s)-1):
            s[layer] =  (1-self.lambda_decay)*s[layer] + self.lambda_decay*pre_act[layer]
            s[layer] = s[layer].clamp(self.neuronMin, self.neuronMax)
        return s


    def forward(self, args, s, beta = 0, target = None, optim = 'ep'):
        '''
        No support for BPTT yet
        '''
        T, Kmax = self.T, self.Kmax
        # if (optim == 'ep'):
        with torch.no_grad():
            if beta == 0:
                for t in range(T):
                    s = self.stepper(args, s, t)
            else:
                for t in range(Kmax):
                    s = self.stepper(args, s, t, target = target, beta = beta)
        # elif (optim == 'bptt'):
        # for t in range(T-Kmax):
        #     s = self.stepper(args, s, t)

        # for i in range(len(s)):
        #     s[i] = s[i].detach()
        #     s[i].requires_grad = True
            
        # for t in range(Kmax):
        #     s = self.stepper(args,s, t, target = target, beta = beta)
        return s

    def computeGradients(self, args, s, seq, beta):
        batch_size = s[0].size(0)
        coef = 1/(beta*batch_size).float()
        gradW, gradBias = [], []

        for layer in range(len(s)-2):
            gradW.append( coef*(torch.mm(torch.transpose(s[layer], 0, 1), s[layer+1].reshape(batch_size, -1)) - \
                                torch.mm(torch.transpose(seq[layer], 0, 1), seq[layer+1].reshape(batch_size, -1))))
            gradBias.append( coef*(s[layer]-seq[layer]).sum(0))
        # grad_update = coef*torch.einsum('bij,bik->jk', s[-2] - seq[-2], s[-1]) / self.seq_len

        gradW.append( coef*(torch.sum(torch.bmm(torch.transpose(s[-2], 1, 2), s[-1]) - \
                                torch.bmm(torch.transpose(seq[-2], 1, 2), seq[-1]), dim=0)))
        gradBias.append( coef*(s[-2]-seq[-2]).sum(0).sum(0))
        return gradW, gradBias
        

    def updateWeight(self, s, seq, args, beta):

        gradW, gradBias = self.computeGradients(args, s, seq, beta)

        nb_changes = []
        for i in range(len(s)-1):
            if self.W[i].weight.grad is None:
                self.W[i].weight.grad = torch.empty_like(gradW[i]).zero_()
            self.W[i].weight.grad.copy_(gradW[i].float().detach())  
            # if gradW[i].mean() == 0 and gradW[i].std() == 0:
            #     print(f"Layer {gradW[i].shape} - gradW: mean={gradW[i].mean().item():.6f}, std={gradW[i].std().item():.6f}")
            if self.W[i].bias is not None:
                if self.W[i].bias.grad is None:
                    self.W[i].bias.grad = torch.empty_like(gradBias[i]).zero_()
                self.W[i].bias.grad.copy_(gradBias[i].float().detach())
        return nb_changes


    def initHidden(self, args, data):
        '''
        Init the state of the network
        State if a dict, each layer is state["S_layer"]
        Xdata is the the last element of the dict
        '''
        state = []
        size = data.size(0)

        for layer in range(len(args.layersList)-2):
            state.append(torch.zeros(size, args.layersList[layer], requires_grad = False))
        state.append(torch.zeros(data.shape, requires_grad = False))
        state.append(data.float())

        U_free = []
        for state_l in state:
            shape = (self.T, *state_l.shape)  # (T, B, ...)
            U_free.append(torch.rand(shape, device=self.device, generator=self.gen, requires_grad = False))

        # Reuse SAME uniforms for +β and −β (CRN)
        U_nudge = [u[:self.Kmax] for u in U_free]

        # Stash for later use in your phase loops
        self.crn = {
            "free": U_free,
            "nudge": U_nudge,
        }
        return state



