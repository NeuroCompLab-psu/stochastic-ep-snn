from abc import abstractmethod
from typing import Sequence, NamedTuple, Optional, Tuple, Callable, Iterable
import dataclasses
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from module import LayerParams, IDynamicLayer, PropDirectionOptions, LayerParams, \
    ISimpleUpdateFunction, rho, drho, SimpleLayerController
import copy

def grad_sigmoid(x):
    # return torch.exp(-x)/torch.pow(1 + torch.exp(-x), 2) 
    elem = torch.exp(-4 * (-0.5 + x))
    return (4 * elem)/ torch.pow(1 + elem, 2)
def last(iterable):
    gen = iter(iterable)
    x = next(gen)
    for x in gen:
        pass
    return x

def eqprop_step(layer_states: Sequence[IDynamicLayer], x_data, beta, y_data: Optional[torch.Tensor] = None, direction ='neutral') -> Sequence[IDynamicLayer]:
    assert direction in (PropDirectionOptions.FORWARD, PropDirectionOptions.BACKWARD, PropDirectionOptions.NEUTRAL)
    layer_ix = range(len(layer_states)) if direction in (PropDirectionOptions.FORWARD, PropDirectionOptions.NEUTRAL) else range(len(layer_states))[::-1]
    layer_states = list(layer_states)
    new_layers = [None]*len(layer_states)

    for ix in layer_ix:
        if (y_data is not None and ix == len(layer_states) - 1):
            pressure = beta * 2*(y_data - layer_states[-1].potential) 
        else:
            pressure = None
        new_state = layer_states[ix](
            x_aft = None if ix==0 else layer_states[ix - 1].output,
            x_fore = layer_states[ix + 1].output if ix < len(layer_states) - 1 else None,
            clamp = x_data if ix==0 else None,
            pressure = pressure
        )
        new_layers[ix] = new_state
        if direction in (PropDirectionOptions.FORWARD, PropDirectionOptions.BACKWARD):
            layer_states[ix] = new_state
    return new_layers


def eqprop_fast_forward_step(layer_states: Sequence[IDynamicLayer], x_data):
    layer_states = list(layer_states)
    new_layers = []
    for ix, layer in enumerate(layer_states):
        new_state = layer_states[ix](
            x_aft = None if ix==0 else new_layers[-1].output,
            x_fore = None,
            clamp = x_data if ix==0 else None,
            pressure = None
        )
        new_layers.append(new_state)
    return new_layers


def eqprop_update(negative_acts, positive_acts, ws, bs, learning_rate, beta, bidirectional, l2_loss = None):

    n_samples = negative_acts[0].shape[0]
    if bidirectional is False:
        w_grads = [-na_pre.t()  @ (pa_post-na_post) / float(n_samples) for na_pre, pa_post, na_post in zip(negative_acts[:-1], positive_acts[1:], negative_acts[1:])]
    elif bidirectional is True:
        w_grads = []
        for w, na_pre, pa_post, na_post in zip(ws, negative_acts[:-1], positive_acts[1:], negative_acts[1:]):
            if len(na_post.shape) == 4:
                h = na_pre.shape[2] - w[0].kernel_size[0] + 1 + 2 * w[0].padding[0]
                unpool_size = (h, h)
                pa_post = F.interpolate(pa_post/4, size=unpool_size) #TODO
                na_post = F.interpolate(na_post/4, size=unpool_size) #TODO
                grad = F.conv2d(-na_pre.permute(1,0,2,3), (pa_post-na_post).permute(1,0,2,3) / 2, padding=w[0].padding).permute(1,0,2,3) / float(n_samples)
                # grad = F.conv2d(-na_pre.permute(1,0,2,3), post.permute(1,0,2,3), padding=w[0].padding).permute(1,0,2,3) / float(n_samples)
                w_grads.append(grad)
            else: 
                na_pre = na_pre.view(na_pre.shape[0], -1)
                w_grads.append((-na_pre.t() @ (pa_post-na_post)).t() / float(n_samples) /2)
        if bidirectional:
            w_grads_temp = w_grads[:1]
            for w, wg, pa_pre, na_pre, na_post in zip(ws[1:], w_grads[1:], positive_acts[1:-1], negative_acts[1:-1], negative_acts[2:]):
                if len(na_post.shape) == 4:
                    h = pa_pre.shape[2] - w[0].kernel_size[0] + 1 + 2 * w[0].padding[0]
                    unpool_size = (h, h)
                    na_post = F.interpolate(na_post/4, size=unpool_size) #TODO
                    grad = F.conv2d((pa_pre-na_pre).permute(1,0,2,3) / 2 , na_post.permute(1,0,2,3), padding=w[0].padding).permute(1,0,2,3) / float(n_samples)
                    w_grads_temp.append(wg - grad)
                else:
                    pa_pre = na_pre.view(pa_pre.shape[0], -1)
                    na_pre = na_pre.view(na_pre.shape[0], -1)
                    w_grads_temp.append(wg - (((pa_pre-na_pre).t() /2) @ na_post).t() / float(n_samples))
            w_grads = w_grads_temp
    
    b_grads = []
    for b, na_pre, pa_post, na_post in zip(bs, negative_acts[:-1], positive_acts[1:], negative_acts[1:]):
        if b is None:
            b_grads.append(None)
            continue
        if len(na_pre.shape) == 4:
            if len(pa_post.shape) == 2:
                pa_post = pa_post.reshape(pa_post.shape[0], b.shape[0], int(math.sqrt(pa_post.shape[1]/b.shape[0])), int(math.sqrt(pa_post.shape[1]/b.shape[0])))
            if len(na_post.shape) == 2:
                na_post = na_post.reshape(na_post.shape[0], b.shape[0], int(math.sqrt(na_post.shape[1]/b.shape[0])), int(math.sqrt(na_post.shape[1]/b.shape[0])))
        grad = -torch.mean((pa_post-na_post), dim=0)
        if len(grad.shape) > 1:
            grad = grad.view(grad.shape[0], -1).mean(dim=-1)
        b_grads.append(grad)
    # if l2_loss is not None:
    #     w_grads = [(1-l2_loss)*wg for wg in w_grads]
    #     b_grads = [(1-l2_loss)*bg for bg in b_grads]
    if not isinstance(learning_rate, (list, tuple)):
        learning_rate = [learning_rate]*len(ws)
    for w, w_grad, lr in zip(ws, w_grads, learning_rate):
        w[0].weight.data = w[0].weight.data - lr/beta * w_grad
    new_ws = copy.deepcopy(ws)
    new_bs = []
    for b, b_grad, lr in zip(bs, b_grads, learning_rate):
        if b is None:
            new_bs.append(None)
            continue
        new_bs.append(b - lr/beta * b_grad)
    del ws
    return new_ws, new_bs


def _params_vals_to_params(ws: Sequence[torch.Tensor], bs: Sequence[torch.Tensor]):
    param = []
    for i in range(len(ws)+1):
        if i == 0:
            w_aft = None
        else:
            w_aft = ws[i-1]
        if i<len(ws):
            w_fore = ws[i]
        else:
            w_fore = None
        if i==0:
            b = None
        else:
            b = bs[i-1]
        param.append(LayerParams(w_aft=w_aft, w_fore=w_fore, b=b))
    return param

def uniform(low, high, size):
    return (high-low)*torch.rand(size) + low

def calculate_output_shapes(h_in, w_in, kernel_size, padding, dilation, stride):
    h_out = (h_in + 2 * padding - dilation*(kernel_size-1)-1)//stride + 1
    w_out = (w_in + 2 * padding - dilation*(kernel_size-1)-1)//stride + 1
    return h_out, w_out

def initialize_params(layer_sizes: Sequence[int], initial_weight_scale=1.) -> Sequence[LayerParams]:
    ws = []
    bs = []
    pool_kernel_size = 2 
    pool_stride = 2
    pool_dilation = 1
    pool_padding = 0 
    def my_scaled_init(m):
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.kaiming_uniform_(m.weight, math.sqrt(6))
            m.weight.data.mul_(initial_weight_scale)
            if m.bias is not None:
                fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(m.weight)
                bound = 1 / math.sqrt(fan_in)
                torch.nn.init.uniform_(m.bias, -bound, bound)
                m.bias.data.mul_(initial_weight_scale)
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.kaiming_uniform_(m.weight, math.sqrt(5))
            # m.weight.data.mul_(initial_weight_scale)
            if m.bias is not None:
                fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(m.weight)
                bound = 1 / math.sqrt(fan_in)
                torch.nn.init.uniform_(m.bias, -bound, bound)
                m.bias.data.mul_(initial_weight_scale)
    ifBias = False
    for id in range(len(layer_sizes)-1):
        if len(layer_sizes[id]) == 3:
            in_channels, h_in, w_in = layer_sizes[id]
            out_channel, kernel_size, stride, padding, ifpool = layer_sizes[id+1]
            # Calculate shapes after conv
            h_out, w_out = calculate_output_shapes(h_in, w_in, kernel_size, padding, 1, stride)
            if ifpool:
                 # Calculate shapes after pooling
                h_in, w_in = calculate_output_shapes(h_out, w_out, pool_kernel_size, pool_padding, pool_dilation, pool_stride)
                # Construct layers
                conv_layer = torch.nn.Sequential(torch.nn.Conv2d(in_channels, out_channel, kernel_size, stride, padding, bias=ifBias),
                                       torch.nn.AvgPool2d(pool_kernel_size, stride=pool_stride))
            else:
                conv_layer = torch.nn.Sequential(torch.nn.Conv2d(in_channels, out_channel, kernel_size, stride, padding, bias=ifBias))
            my_scaled_init(conv_layer[0])
            ws.append(conv_layer)
            in_channels = out_channel
            bs.append(conv_layer[0].bias)
        if len(layer_sizes[id]) == 5:
            in_channels, _, _, _, _ = layer_sizes[id]
            if len(layer_sizes[id+1]) == 1:
                # last conv layer
                input_size = in_channels * h_in * w_in
                linear_layer = torch.nn.Sequential(torch.nn.Linear(input_size, layer_sizes[id+1][0], bias=ifBias))
                my_scaled_init(linear_layer[0])
                ws.append(linear_layer)
                bs.append(linear_layer[0].bias)
            else:
                out_channel, kernel_size, stride, padding, ifpool = layer_sizes[id+1]
                # Calculate shapes after conv
                h_out, w_out = calculate_output_shapes(h_in, w_in, kernel_size, padding, 1, stride)
                if ifpool:
                    # Calculate shapes after pooling
                    h_in, w_in = calculate_output_shapes(h_out, w_out, pool_kernel_size, pool_padding, pool_dilation, pool_stride)
                    conv_layer = torch.nn.Sequential(torch.nn.Conv2d(in_channels, out_channel, kernel_size, stride, padding, bias=ifBias),
                                       torch.nn.AvgPool2d(pool_kernel_size, stride=pool_stride))
                else:
                    conv_layer = torch.nn.Sequential(torch.nn.Conv2d(in_channels, out_channel, kernel_size, stride, padding, bias=ifBias))
                my_scaled_init(conv_layer[0])
                ws.append(conv_layer)
                in_channels = out_channel
                bs.append(conv_layer[0].bias)
        elif len(layer_sizes[id]) == 1:
            linear_layer = torch.nn.Sequential(torch.nn.Linear(layer_sizes[id][0], layer_sizes[id+1][0], bias=ifBias))
            my_scaled_init(linear_layer[0])
            ws.append(linear_layer)
            bs.append(linear_layer[0].bias)
    for w in ws:
        print(w)
    return _params_vals_to_params(ws, bs)

def initialize_states(layer_constructor: Callable[[int, LayerParams], IDynamicLayer], layer_sizes: list, 
                           n_samples: int, params: Sequence[LayerParams], test_mode=False) -> Sequence[IDynamicLayer]:
    states = []
    pool_kernel_size = 2 
    pool_stride = 2
    pool_dilation = 1
    pool_padding = 0 
    for sizes, p in zip(layer_sizes, params):
        if len(sizes) == 5:
            _, kernel_size, stride, padding, ifpool = sizes
            h_in, w_in = calculate_output_shapes(h_in, w_in, kernel_size, padding, 1, stride)
            if ifpool:
                h_in, w_in = calculate_output_shapes(h_in, w_in, pool_kernel_size, pool_padding, pool_dilation, pool_stride)
            states.append(layer_constructor[0]((n_samples, p.n_units, h_in, w_in), p))
        elif len(sizes) == 3:
            _, h_in, w_in = sizes
            states.append(layer_constructor[0]((n_samples, p.n_units, h_in, w_in), p))
        elif len(sizes) == 1:
            states.append(layer_constructor[1]((n_samples, p.n_units), p))
        
        if test_mode: states[-1].train = False
    return states

def output_from_state(states: Sequence[IDynamicLayer]):
    return states[-1].potential

def run_negative_phase(x_data, layer_states: Sequence[IDynamicLayer], n_steps, prop_direction) -> Iterable[Sequence[IDynamicLayer]]:
    if prop_direction==PropDirectionOptions.SWAP:
        prop_direction = PropDirectionOptions.FORWARD
    if prop_direction==PropDirectionOptions.FASTFORWARD:
        for t in range(n_steps):
            layer_states = eqprop_fast_forward_step(layer_states=layer_states, x_data=x_data)
            yield layer_states
    else:
        for t in range(n_steps):
            layer_states= eqprop_step(layer_states=layer_states, x_data = x_data, y_data=None, beta=0, direction=prop_direction)
            yield layer_states

def run_positive_phase(x_data, y_data, beta, layer_states: Sequence[IDynamicLayer], n_steps, prop_direction) -> Iterable[Sequence[IDynamicLayer]]:
    if prop_direction==PropDirectionOptions.SWAP:
        prop_direction = PropDirectionOptions.BACKWARD
    for t in range(n_steps):
        layer_states = eqprop_step(layer_states=layer_states, x_data = x_data, y_data=y_data, beta=beta, direction=prop_direction)
        yield layer_states

def run_inference(x_data, states: Sequence[IDynamicLayer], n_steps: int, prop_direction=PropDirectionOptions.NEUTRAL):
    negative_states = last(run_negative_phase(x_data=x_data, layer_states=states, n_steps=n_steps, prop_direction=prop_direction))
    return output_from_state(negative_states)

def run_eqprop_training_update(x_data, y_data, layer_states: Sequence[IDynamicLayer], beta: float, random_flip_beta: bool,
                               learning_rate: float, n_negative_steps: int, n_positive_steps: int, layer_sizes: Sequence[Sequence[int]],
                               layer_constructor: Optional[Callable[[int, LayerParams], IDynamicLayer]]=None,
                               bidirectional:bool=True, l2_loss:Optional[float]=None, renew_activations:bool = True, prop_direction=PropDirectionOptions.NEUTRAL, splitstream=False) -> Sequence[IDynamicLayer]:
    
    if isinstance(prop_direction, (list, tuple)):
        negative_prop_direction, positive_prop_direction = prop_direction
    else:
        negative_prop_direction, positive_prop_direction = prop_direction, prop_direction
    this_beta = beta*(torch.randint(2, size=()).float()*2-1) if random_flip_beta else beta
    free_states = last(run_negative_phase(x_data=x_data, layer_states=layer_states, n_steps=n_negative_steps, prop_direction=negative_prop_direction))
    positive_states = last(run_positive_phase(x_data=x_data, layer_states=copy.deepcopy(free_states), beta=this_beta, y_data=y_data, n_steps=n_positive_steps, prop_direction=positive_prop_direction))
    negative_states = last(run_positive_phase(x_data=x_data, layer_states=copy.deepcopy(free_states), beta=-this_beta, y_data=y_data, n_steps=n_positive_steps, prop_direction=positive_prop_direction))

    if splitstream:
        negative_states = last(run_negative_phase(x_data=x_data, layer_states=negative_states, n_steps=n_positive_steps, prop_direction=positive_prop_direction))
    ws, bs = zip(*((s.params.w_aft, s.params.b) for s in layer_states[1:]))
    neg_acts, pos_acts = [[ls.potential for ls in later_state] for later_state in (negative_states, positive_states)]
    new_ws, new_bs = eqprop_update(
        negative_acts=neg_acts,
        positive_acts=pos_acts,
        ws=ws,
        bs=bs,
        learning_rate=learning_rate,
        beta=this_beta,
        bidirectional=bidirectional,
        l2_loss=l2_loss)
    new_params = _params_vals_to_params(new_ws, new_bs)
    
    if renew_activations:
        assert layer_constructor is not None, 'If you choose renew_activations true, you must provide a layer constructor.'
        new_states = initialize_states(n_samples=x_data.shape[0], params=new_params, 
                                       layer_constructor=layer_constructor, layer_sizes=layer_sizes,)
    else:
        new_states = [dataclasses.replace(s, params=p) for s, p in zip(positive_states, new_params)]
    return new_states, free_states