import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import math
import collections
import random
seed = 0
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)
def my_hard_sig(x):
    return ((1+F.hardtanh(x-1))*0.5)

def my_sigmoid(x):
    return (1/(1+torch.exp(-4*(x-0.5))))

def relu(x):
    return (F.relu(x))

def calculate_output_shapes(h_in, w_in, kernel_size, padding, stride):
    h_out = (h_in + 2 * padding - (kernel_size-1)-1)//stride + 1
    w_out = (w_in + 2 * padding - (kernel_size-1)-1)//stride + 1
    return h_out, w_out
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    

class LIF(nn.Module):
    """Leaky-Integrate-and-Fire (LIF).

    LIF dynamics abstracts to:
    v[t] = v[t-1] * (1-dv) + Input  # neuron voltage
    s_out = v[t] > vth                                         # spike if threshold is exceeded
    v[t] = 0                                                   # reset at spike
    """
    def __init__(self, shape=1, vth=1, dv=0.01, refrac=0.5, rho_decay=0.1, device=device):
        super(LIF, self).__init__()
        self.shape = shape
        self.vth = vth
        self.dv = dv
        self.time_diff = 100 #100
        self.refrac = refrac
        self.reset = 0.
        self.rho_decay = rho_decay
        self.v = torch.zeros(self.shape).to(device)
        self.v_a = torch.zeros(self.shape).to(device)
        self.refrac_count = torch.zeros(self.shape).to(device)
        self.rho = torch.zeros(self.shape).to(device)
        self.rho_n = torch.zeros(self.shape).to(device)
        self.s = torch.zeros(self.shape).to(device)
        self.rho_rate = torch.zeros(self.shape).to(device)
        self.rho_memory = []
        self.spike_sum = torch.zeros(self.shape).to(device)
        self.comp = torch.FloatTensor(self.shape).uniform_(0, 1.).to(device)
        self.r_dq = collections.deque([])
        self.avg_rate = torch.zeros(self.shape).to(device)
        self.layer_norm = torch.nn.LayerNorm(self.shape).to(device)
        self.attacked_pattern = torch.zeros(self.shape).to(device)
    def attn_spikes(self, query, key):
        scale = .2
        value = key
        qk_val = torch.softmax(scale * torch.bmm(torch.tensor(query, dtype=float), torch.transpose(torch.tensor(key, dtype=float), 1, 2)), dim=-1)
        attention_output = torch.bmm(qk_val, torch.tensor(value, dtype=float))
        return attention_output.numpy()

    def attn_mech(self, query, key):
        seq = 28
        query = query.reshape(seq,int(784/seq))#int(784/seq))
        scale = .2#.25
        value = key
        qk_val = torch.softmax(scale * torch.matmul(torch.tensor(query, dtype=float), torch.transpose(torch.tensor(key, dtype=float), 0, 1)), dim=-1)
        attention_output = torch.matmul(qk_val, torch.tensor(value, dtype=float))
        return attention_output.numpy().reshape(-1)

    def nudge(self, val):
        self.v -= val

    def forward(self, current, key = None, isattacked = False):
        comp = torch.FloatTensor(self.shape).uniform_(0.33,.95).to(device)
        if isattacked:
            val = 0.6
            current[29] = val #1*28 + 1
            current[30] = val
            current[57] = val
            current[58] = val #2*28 + 2
            #current += self.attacked_pattern
        self.v = self.v * (1-self.dv)
        self.v = self.v + ((self.refrac_count <= self.refrac).float() * (current))
        self.refrac_count -= 1
        self.s = (self.v >= self.vth).float()
        map1 = self.s.clone().bool()
        self.rho_n = self.rho_n * (1-self.rho_decay)
        self.rho_n += self.s
        self.rho = self.rho * (1-self.rho_decay)
        self.rho += self.s
        self.rho_memory.append(self.rho)
        # self.refrac_count = np.ma.masked_array(self.refrac_count, map1)
        # self.refrac_count = self.refrac_count.filled(self.refrac)
        # self.refrac_count = np.array(self.refrac_count)
        self.refrac_count[map1] = self.refrac
        
        # self.v = np.ma.masked_array(self.v, map1)
        # self.v = self.v.filled(self.reset)
        # self.v = np.array(self.v)
        self.v[map1] = self.reset
        time_step = self.time_diff + 10
        smooth_period = 10
        if len(self.rho_memory) == time_step:  # 100
            for i in range(smooth_period):
                self.r_dq.append((self.rho_memory[-1 - i] - self.rho_memory[-1 - self.time_diff - i]))
                self.rho_rate += ((self.rho_memory[-1 - i] - self.rho_memory[-1 - self.time_diff - i]))
            self.rho_rate /= smooth_period
        if len(self.rho_memory) > time_step:
            self.rho_rate *= smooth_period
            x = self.r_dq.popleft()
            self.rho_rate -= x
            self.rho_rate += (self.rho_memory[-1] - self.rho_memory[-1 - self.time_diff])
            self.r_dq.append((self.rho_memory[-1] - self.rho_memory[-1 - self.time_diff]))
            self.rho_rate /= smooth_period
        return self.s, self.rho
    
class MLP(nn.Module):
    def __init__(self, neurons_layer_shapes, v_li=0.2, nu=[5e-4, 2e-4, 1e-4], free_phase_time=200, nudge_phase_time=20, beta_nudge=0.5,
                 activation=my_hard_sig, vth=1, dv=0.01, refrac=0.5, rho_decay=0.1, device=device):
        super(MLP, self).__init__()
        
        self.neurons_layer_shapes = neurons_layer_shapes
        self.softmax = False    #Softmax readout is only defined for CNN and VFCNN       
        self.nc = self.neurons_layer_shapes[-1][0]

        # Learning parameters
        self.v_li = v_li
        self.nu = nu
        self.free_phase_time = free_phase_time
        self.nudge_phase_time = nudge_phase_time
        self.beta_nudge = beta_nudge
        self.activation = activation
        # Print all parameters
        print(f'Activation: {activation}')
        print(f'v_li: {v_li}')
        print(f'nu: {nu}')
        print(f'free_phase_time: {free_phase_time}')
        print(f'nudge_phase_time: {nudge_phase_time}')
        print(f'beta_nudge: {beta_nudge}')
        print(f'vth: {vth}')
        print(f'dv: {dv}')
        print(f'refrac: {refrac}')
        print(f'rho_decay: {rho_decay}')
        print(f'device: {device}')

        # Spiking Neurons parameters
        self.vth = vth
        self.dv = dv
        self.refrac = refrac
        self.rho_decay = rho_decay

        # Synapses
        self.weights = nn.ModuleList()
        
        self.device = device
        self._init_architecture()
        self._init_weights()
        self.weights.to(device)
        self.init_layers()
        self._init_readouts()
        self.layers = None


    def _init_architecture(self):
        ifBias = False
        in_channel, h_in, w_in = self.neurons_layer_shapes[0]
        prev_shape = None
        for idx in range(1, len(self.neurons_layer_shapes)):
            current_shape = self.neurons_layer_shapes[idx]
            if len(current_shape) == 4:
                # Create Conv layers
                out_channel, kernel_size, stride, padding = current_shape
                h_in, w_in = calculate_output_shapes(h_in, w_in, kernel_size, padding, stride)
                self.weights.append(nn.Conv2d(in_channel, out_channel, kernel_size, stride, padding, bias=ifBias))
                in_channel = out_channel
            elif len(current_shape) == 3:
                kernel_size, stride, padding = current_shape
                h_in, w_in = calculate_output_shapes(h_in, w_in, kernel_size, padding, stride)
                self.weights.append(nn.MaxPool2d(kernel_size, stride=stride, padding=padding))
            else:
                # Create FC layers
                if prev_shape is None:
                    prev_shape = in_channel * h_in * w_in
                self.weights.append(nn.Linear(prev_shape, current_shape[0], bias=ifBias))
                prev_shape = current_shape[0]
    
    def _init_weights(self, initial_weight_scale=1.):
        for i, m in enumerate(self.weights):
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_uniform_(m.weight, math.sqrt(10))
                
                # torch.nn.init.kaiming_normal_(m.weight, math.sqrt(6))
                m.weight.data.mul_(initial_weight_scale)
                if m.bias is not None:
                    fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in)
                    # torch.nn.init.uniform_(m.bias, -bound, bound)
                    torch.nn.init.normal_(m.bias, 0, bound)
                    m.bias.data.mul_(initial_weight_scale)
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight, math.sqrt(10))
                
                # torch.nn.init.kaiming_normal_(m.weight, math.sqrt(6))
                if i == len(self.weights) - 1:
                    m.weight.data.mul_(initial_weight_scale * 10)
                else:
                    m.weight.data.mul_(initial_weight_scale)

                if m.bias is not None:
                    fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in)
                    # torch.nn.init.uniform_(m.bias, -bound, bound)
                    torch.nn.init.normal_(m.weight, 0, bound)
                    m.bias.data.mul_(initial_weight_scale)


    def init_weights(self):
        weights = []
        for i in range(len(self.neurons_layer_shapes) - 2):
            weights.append(0.01 * torch.FloatTensor(self.neurons_layer_shapes[i], self.neurons_layer_shapes[i + 1]).normal_(0,1).to(device))
        weights.append(0.1 * torch.FloatTensor(self.neurons_layer_shapes[-2], self.neurons_layer_shapes[-1]).normal_(0,1).to(device))
        return weights

    def _init_layers(self, batch_size=1):
        self.layers = []
        for i in range(len(self.neurons_layer_shapes)):
            self.layers.append(LIF(shape=(batch_size, self.neurons_layer_shapes[i]),
                            vth=self.vth, dv=self.dv, refrac=self.refrac, rho_decay=self.rho_decay,
                            device=device))
            
    def init_layers(self, batch_size=1):
        self.layers = []
        in_channel, h_in, w_in = self.neurons_layer_shapes[0]
        for i in range(1, len(self.neurons_layer_shapes)):
            current_shape = self.neurons_layer_shapes[i]
            if len(current_shape) == 4:
                # Create Conv layers
                out_channel, kernel_size, stride, padding = current_shape
                state_shape = (batch_size, in_channel, h_in, w_in)
                self.layers.append(LIF(shape=state_shape, vth=self.vth, dv=self.dv, refrac=self.refrac, 
                                       rho_decay=self.rho_decay, device=device))
                h_in, w_in = calculate_output_shapes(h_in, w_in, kernel_size, padding, stride)
                in_channel = out_channel
                
            elif len(current_shape) == 3:
                kernel_size, stride, padding = current_shape
                h_in, w_in = calculate_output_shapes(h_in, w_in, kernel_size, padding, stride)
                if len(self.neurons_layer_shapes[i+1]) == 1:
                    state_shape = (batch_size, in_channel * h_in * w_in)
                    self.layers.append(LIF(shape=state_shape, vth=self.vth, dv=self.dv, refrac=self.refrac, 
                            rho_decay=self.rho_decay, device=device))
            else:
                state_shape = (batch_size, self.neurons_layer_shapes[i][0])
                self.layers.append(LIF(shape=state_shape, vth=self.vth, dv=self.dv, refrac=self.refrac, 
                                       rho_decay=self.rho_decay, device=device))
    def _init_readouts(self):
        self.readouts = []
        for i in range(len(self.layers)):
            shape_0 = torch.prod(torch.tensor(list(self.layers[i].rho.size())))
            self.readouts.append(torch.rand(self.nc, shape_0).to(device))
        return

    def compute_conv_grad(self, weight_i, pooling_idx, pre_rho_rate, post_rho_rate, pre_s, post_s):
        h = pre_s.shape[2] - self.weights[weight_i].kernel_size[0] + 1 + 2 * self.weights[weight_i].padding[0]        
        unpool_size = (post_rho_rate.shape[0], self.weights[weight_i].weight.shape[0], h, h)
        post_rho_rate = F.max_unpool2d(post_rho_rate, pooling_idx[weight_i+1],
                              kernel_size=self.weights[weight_i+1].kernel_size,
                              stride=self.weights[weight_i+1].stride,
                              output_size=unpool_size)
        grad = F.conv2d(pre_s.permute(1,0,2,3), post_rho_rate.permute(1,0,2,3), padding=self.weights[weight_i].padding)
        post_s = F.max_unpool2d(post_s, pooling_idx[weight_i+1],
                              kernel_size=self.weights[weight_i+1].kernel_size,
                              stride=self.weights[weight_i+1].stride,
                              output_size=unpool_size)
        grad += F.conv2d(pre_rho_rate.permute(1,0,2,3), post_s.permute(1,0,2,3), padding=self.weights[weight_i].padding)
        grad = grad.permute(1,0,2,3)

        return grad
    
    def reshape_2d_state(self, state, out_shape):
        return state.reshape(state.shape[0], out_shape, 
                            int(math.sqrt(state.shape[1]/out_shape)), 
                            int(math.sqrt(state.shape[1]/out_shape)))

    #Algo
    def run_network(self, input_current, beta, label=None,  phase='free'):
        time_steps = self.free_phase_time if phase == 'free' else self.nudge_phase_time
        nudge_rho = self.layers[-1].rho
        batch_size = input_current.shape[0]
        #Run the neurons
        pooling_idx = [None] * len(self.weights)
        for t in range(time_steps):
            input_0 = input_current
            input_i = []
            idx_w = 0
            for i in range(len(self.layers) - 2):
                nudge_value = 0
                if beta and i != 0:
                    nudge_value = self.v_li*self.layers[i+1].rho - torch.mm(F.one_hot(label, num_classes=self.nc).float(), self.readouts[i+1])
                if isinstance(self.weights[idx_w], nn.Conv2d):
                    forward_input = F.conv2d(self.layers[i].s, self.weights[idx_w].weight, bias=None,
                                                stride=self.weights[idx_w].stride, padding=self.weights[idx_w].padding)
                    forward_input, pooling_idx[idx_w+1] = F.max_pool2d(forward_input, self.weights[idx_w+1].kernel_size, stride=self.weights[idx_w+1].stride, 
                                                 padding=self.weights[idx_w+1].padding, return_indices=True)
                    if isinstance(self.weights[idx_w+2], nn.Conv2d):
                        if len(self.layers[i+2].s.shape) == 2:
                            # Handle transition from conv to fc
                            channels_in = self.weights[idx_w+2].weight.shape[0]
                            backward_input = self.layers[i+2].s
                            backward_input = self.reshape_2d_state(backward_input, channels_in)
                        h = self.layers[i+1].s.shape[2] - self.weights[idx_w+2].kernel_size[0] + 1 + 2 * self.weights[idx_w+2].padding[0]        
                        unpool_size = (backward_input.shape[0], self.weights[idx_w+2].weight.shape[0], h, h)
                        if pooling_idx[idx_w+3] is None:
                            pooling_idx[idx_w+3] = torch.zeros_like(backward_input, dtype=torch.int64)
                        sample = backward_input[0, 2, 2:5, 2:5].unsqueeze(0).unsqueeze(1)
                        sample_idx = pooling_idx[idx_w+3][0, 2, 2:5, 2:5].unsqueeze(0).unsqueeze(1)
                        # print(sample, F.max_unpool2d(sample, sample_idx, 
                        #                                 kernel_size=self.weights[idx_w+3].kernel_size, stride=self.weights[idx_w+3].stride))
                        backward_input = F.max_unpool2d(backward_input, pooling_idx[idx_w+3], 
                                                        kernel_size=self.weights[idx_w+3].kernel_size, stride=self.weights[idx_w+3].stride,
                                                        output_size=unpool_size)
                        backward_input = F.conv_transpose2d(backward_input, self.weights[idx_w+2].weight, padding=self.weights[idx_w+2].padding)
                        
                        idx_w += 1
                    else:
                        backward_input = torch.mm(self.layers[i+2].s,self.weights[idx_w+2].weight)
                        idx_w += 1
                    idx_w += 1

                elif isinstance(self.weights[idx_w], nn.Linear):
                    forward_input = torch.mm(self.layers[i].s, self.weights[idx_w].weight.T)
                    backward_input = torch.mm(self.layers[i+2].s, self.weights[idx_w+1].weight)
                    idx_w += 1

                if len(forward_input.shape) != len(backward_input.shape):
                    forward_input = forward_input.reshape(batch_size, -1)
                
                input_i.append(self.activation(forward_input + backward_input) - beta * nudge_value)
                
            nudge_value = 0
            if beta:
                nudge_value = (self.v_li*(nudge_rho) - F.one_hot(label, num_classes=self.nc))
            input_2 = self.activation(torch.mm(self.layers[-2].s,self.weights[-1].weight.T)) - beta * nudge_value
            self.layers[0](input_0)
            for i in range(1, len(self.layers) - 1):
                self.layers[i](input_i[i-1])
            self.layers[-1](input_2)

            # TODO - update grads
            if phase == 'nudge':
                weight_i = 0
                lr_i = 0
                for layer_i in range(0, len(self.layers)-1):
                    pre_s = self.layers[layer_i].s
                    post_s = self.layers[layer_i+1].s
                    pre_rho_rate = self.layers[layer_i].rho_rate
                    post_rho_rate = self.layers[layer_i+1].rho_rate
                    if isinstance(self.weights[weight_i], nn.Conv2d):
                        if len(post_s.shape) == 2:
                            post_s = self.reshape_2d_state(post_s, self.weights[weight_i].weight.shape[0])
                            post_rho_rate = self.reshape_2d_state(post_rho_rate, self.weights[weight_i].weight.shape[0])
                        grad = self.compute_conv_grad(weight_i, pooling_idx, pre_rho_rate, post_rho_rate, pre_s, post_s)
                        increment = 2
                    elif isinstance(self.weights[weight_i], nn.MaxPool2d):
                        pass
                    elif isinstance(self.weights[weight_i], nn.Linear):
                        grad = torch.mean((torch.bmm(pre_s.reshape(self.layers[layer_i].v.shape[0],-1,1).float(),
                                                     torch.permute(post_rho_rate.reshape(batch_size,-1,1), (0,2,1)))), axis=0)
                        grad += torch.mean((torch.bmm(pre_rho_rate.reshape(self.layers[layer_i].v.shape[0],-1,1),
                                                       torch.permute(post_s.reshape(batch_size,-1,1).float(), (0,2,1)))), axis=0)
                        grad = grad.T
                        increment = 1

                    self.weights[weight_i].weight += grad * self.nu[lr_i]/beta
                    lr_i += 1
                    weight_i += increment
        return self.layers[-1].rho.clone()