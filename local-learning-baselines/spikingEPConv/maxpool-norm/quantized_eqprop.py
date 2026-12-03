
import math
from abc import abstractmethod
from typing import Tuple, Union, Sequence
import torch
from dataclasses import dataclass
from eq_prop import ISimpleUpdateFunction, IDynamicLayer, LayerParams, \
    drho, rho
import torch.nn.functional as F

def my_hard_sig(x):
    return (1+F.hardtanh(x-1))*0.5


def my_sigmoid(x):
    return 1/(1+torch.exp(-4*(x-0.5)))

@dataclass
class StochasticQuantizer(ISimpleUpdateFunction):

    # rng: np.random.RandomState = np.random.RandomState()  # Note... this is not quite correct because rng is stateful

    def __call__(self, x: torch.Tensor) -> Tuple['StochasticQuantizer', torch.Tensor]:
        q = (x>torch.rand(*x.shape)).float()

        return StochasticQuantizer(), q


@dataclass
class ThresholdQuantizer(ISimpleUpdateFunction):

    thresh: float = 0.5

    def __call__(self, x: torch.Tensor) -> Tuple['SigmaDeltaQuantizer', torch.Tensor]:
        q = (x>self.thresh).float()
        return ThresholdQuantizer(self.thresh), q


@dataclass
class SigmaDeltaQuantizer(ISimpleUpdateFunction):

    phi: torch.Tensor = 0.
    thresh: float = 0.5

    def __call__(self, x: torch.Tensor) -> Tuple['SigmaDeltaQuantizer', torch.Tensor]:
        phi_prime = x + self.phi
        q = (phi_prime>self.thresh).float()
        new_phi = phi_prime - q
        return SigmaDeltaQuantizer(new_phi), q


@dataclass
class SecondOrderSigmaDeltaQuantizer(ISimpleUpdateFunction):

    phi1: torch.Tensor = 0.
    phi2: torch.Tensor = 0.

    def __call__(self, x: torch.Tensor) -> Tuple['SecondOrderSigmaDeltaQuantizer', torch.Tensor]:
        phi_1_ = self.phi_1 + x
        phi_2_ = self.phi_2 + phi_1_
        q = (phi_2_ > 0.5).float()
        return SecondOrderSigmaDeltaQuantizer(phi1=phi_1_-q, phi2=phi_2_-q), q


@dataclass
class IdentityFunction(ISimpleUpdateFunction):

    def __call__(self, x):
        return self, x


class IStepSizer(object):

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> Tuple['IStepSizer', float]:
        pass


@dataclass
class ConstantStepSizer(IStepSizer):

    step_size: float

    def __call__(self, x):
        return self, self.step_size


@dataclass
class ScheduledStepSizer(IStepSizer):

    schedule: str
    t: int = 1

    def __call__(self, x):
        step_size = eval(self.schedule, {'exp': math.exp, 'sqrt': math.sqrt}, {'t': self.t})
        return ScheduledStepSizer(schedule=self.schedule, t=self.t+1), step_size


def create_step_sizer(step_schedule):
    if isinstance(step_schedule, (int, float)):
        return ConstantStepSizer(step_schedule)
    elif isinstance(step_schedule, str):
        return ScheduledStepSizer(step_schedule)
    elif callable(step_schedule):
        return step_schedule
    else:
        raise ValueError(f"Invalid step schedule: {step_schedule}")

def create_quantizer(quantizer):
    if quantizer == 'sigma_delta':
        return SigmaDeltaQuantizer() 
    elif quantizer == 'stochastic':
        return StochasticQuantizer()
    elif quantizer == 'threshold':
        return ThresholdQuantizer()
    elif quantizer == 'second_order_sd':
        return SecondOrderSigmaDeltaQuantizer()
    else:
        raise ValueError(f"Invalid quantizer: {quantizer}")


@dataclass
class KestonsStepSizer(IStepSizer):
    """
    As described in:
    https://link.springer.com/article/10.1007/s10994-006-8365-9

    """

    a: float
    b: float
    k: int = 1.
    last_err: torch.Tensor = None
    initial_step: float = 1.
    avg: torch.Tensor = 0.

    def __call__(self, x):
        if isinstance(self.k, (int, float)) and self.k<3:  # todo: Is this ok with torch?
            err = None if self.k==1 else x - self.avg
            k = self.k+1
        else:
            err = x - self.avg
            k = self.k + (self.last_err*err < 0).float()
        step_size = self.initial_step*(self.a/(self.b+k))
        avg = (1-step_size)*self.avg + step_size*x
        new_obj = KestonsStepSizer(initial_step=self.initial_step, last_err=err, k=k, avg=avg, a=self.a, b=self.b)
        return new_obj, step_size


@dataclass
class OptimalStepSizer(IStepSizer):
    """
    As described in:
    https://link.springer.com/article/10.1007/s10994-006-8365-9
    """
    error_stepsize: float = 1  # (nu)
    error_stepsize_target: float = 0.001  # (nu-bar)
    step_size: Union[torch.Tensor, float] = 1.  # (a)
    avg: Union[torch.Tensor, float] = 0  # (theta)
    beta: Union[torch.Tensor, float] = 0.
    delta: Union[torch.Tensor, float] = 0.
    lambdaa: Union[torch.Tensor, float] = 0.
    epsilon: float = 0.
    first_iter: bool = True

    def __call__(self, x):
        error = x-self.avg
        error_stepsize = self.error_stepsize / (1 + self.error_stepsize - self.error_stepsize_target)
        beta = (1-error_stepsize) * self.beta + error_stepsize * error
        delta = (1-error_stepsize) * self.delta + error_stepsize * error**2
        sigma_sq = (delta-beta**2)/(1+self.lambdaa)
        step_size = torch.tensor(1.) if self.first_iter else 1 - (sigma_sq+self.epsilon) / (delta+self.epsilon)
        # step_size = 1 - (sigma_sq+self.epsilon) / (delta+self.epsilon)
        lambdaa = (1-step_size)**2* self.lambdaa + step_size**2  # TODO: Test: Should it be (1-step_size**2) ??
        avg = (1-step_size) * self.avg + step_size * x
        new_obj = OptimalStepSizer(error_stepsize=error_stepsize, error_stepsize_target=self.error_stepsize_target,
            step_size=step_size, avg=avg, beta=beta, delta = delta, lambdaa=lambdaa, epsilon=self.epsilon, first_iter=False)

        if torch.any(torch.isnan(avg)):
            raise Exception()
        return new_obj, step_size


@dataclass
class PredictiveEncoder(ISimpleUpdateFunction):

    lambda_stepper: IStepSizer
    quantizer: ISimpleUpdateFunction
    last_input: torch.Tensor = 0.

    def __call__(self, x):
        new_lambda_state, lambdaa = self.lambda_stepper(x)
        prediction_error = x - (1-lambdaa)*self.last_input
        pre_code = prediction_error/lambdaa
        new_quantizer, q = self.quantizer(pre_code)
        new_encoder = PredictiveEncoder(lambda_stepper=new_lambda_state, quantizer=new_quantizer, last_input=x, )
        return new_encoder, q


@dataclass
class PredictiveDecoder(ISimpleUpdateFunction):

    lambda_stepper: IStepSizer
    last_reconstruction: torch.Tensor = 0.

    def __call__(self, x):
        lambdaa_stepper, lambdaa = self.lambda_stepper(x)
        reconstruction = (1-lambdaa)*self.last_reconstruction + lambdaa*x
        return PredictiveDecoder(lambda_stepper=lambdaa_stepper, last_reconstruction=reconstruction), reconstruction


@dataclass
class EncodingDecodingNeuronLayer(IDynamicLayer):

    encoder: ISimpleUpdateFunction
    decoder: ISimpleUpdateFunction
    stepper: IStepSizer
    pool_idx: torch.Tensor
    
    @classmethod
    def get_partial_constructor(cls, encoder, decoder, stepper):
        def partial_constructor(hidden_shapes: Sequence[int], params: LayerParams):
            return EncodingDecodingNeuronLayer(
                params=params,
                output=torch.zeros(hidden_shapes),
                potential = torch.zeros(hidden_shapes),
                encoder=encoder,
                decoder=decoder,
                stepper=stepper,
                pool_idx=None
            )
        return partial_constructor

    @classmethod
    def get_simple_constructor(cls, epsilons, quantizer, lambdas=None):

        stepper = create_step_sizer(epsilons)

        quantizer = create_quantizer(quantizer)
        if lambdas is None:
            encoder = quantizer
            decoder = IdentityFunction()
        else:
            lambda_stepper = create_step_sizer(lambdas)
            encoder = PredictiveEncoder(lambda_stepper=lambda_stepper, quantizer=quantizer)
            decoder = PredictiveDecoder(lambda_stepper=lambda_stepper)

        return cls.get_partial_constructor(encoder=encoder, decoder=decoder, stepper=stepper)

    def __call__(self, x_aft=None, x_fore=None, pressure = None, clamp = None, unpool_idx=None, scale=False) -> 'EncodingDecodingNeuronLayer':
        # Compare to SimpleLayerController.__call__
        if clamp is not None:
            potential = clamp
            decoder = self.decoder
            stepper = self.stepper
            potential
        else:
            
            n_samples = x_aft.shape[0] if x_aft is not None else x_fore.shape[0]
            incoming_signal = torch.zeros((n_samples, self.params.n_units))
            if x_aft is not None:
                if len(x_aft.shape) > 2:
                    x_aft = x_aft.view(x_aft.shape[0], -1)
                incoming_signal += x_aft @ self.params.w_aft[0].weight.t()
            if x_fore is not None:
                incoming_signal += x_fore @ self.params.w_fore[0].weight 
            decoder, input_pressure = self.decoder(incoming_signal)
            if self.params.b is not None:
                input_pressure = input_pressure + bias
            total_pressure = drho(self.potential)*input_pressure
            if pressure is not None:  # Now we apply any external pressures
                total_pressure += pressure
            stepper, eps = self.stepper(total_pressure)
            p = (1-eps)*self.potential + eps * total_pressure
            if scale: 
                p /= 2
            potential = torch.clamp(p, 0, 1)  # Euler integration with clipping to possible range
            del incoming_signal, total_pressure, input_pressure
            
        post_potential = rho(potential)
        encoder, output = self.encoder(post_potential)
        ret_layer = EncodingDecodingNeuronLayer(
            potential=potential,
            params = self.params,
            output = output,
            encoder=encoder,
            decoder=decoder,
            stepper=stepper,
            pool_idx=None
        )
        del post_potential, potential, output, encoder, decoder, stepper
        return ret_layer    

def normalize(x, dim=(2,3)):
    if len(x.shape) == 4:
        h = x.shape[3]
        bs = x.shape[0]
        chl = x.shape[1]
        if isinstance(dim, tuple):
            if len(dim) == 4:
                mean_x = x.mean()
                std_x = x.std()
                x = (x - mean_x) / (std_x + 1e-6)
            elif len(dim) == 3:
                if dim == (0,2,3):
                    mean_x = x.mean(dim=dim).repeat(bs,h,h,1)
                    std_x = x.std(dim=dim).repeat(bs,h,h,1)
                    x = (x - mean_x.permute(0,3,1,2)) / (std_x.permute(0,3,1,2) + 1e-6)
                elif dim == (1,2,3):
                    mean_x = x.mean(dim=dim).repeat(chl,h,h,1)
                    std_x = x.std(dim=dim).repeat(chl,h,h,1)
                    x = (x - mean_x.permute(3,0,1,2)) / (std_x.permute(3,0,1,2) + 1e-6)
            elif len(dim) == 2:
                if dim == (2,3):
                    mean_x = x.mean(dim=dim).repeat(h,h,1,1)
                    std_x = x.std(dim=dim).repeat(h,h,1,1)
                    x = (x - mean_x.permute(dim[0],dim[1],0,1)) / (std_x.permute(dim[0],dim[1],0,1) + 1e-6)
                if dim == (0,1):
                    mean_x = x.mean(dim=dim).repeat(bs,chl,1,1)
                    std_x = x.std(dim=dim).repeat(bs,chl,1,1)
                    x = (x - mean_x) / (std_x + 1e-6)
        elif isinstance(dim, int):
            if dim == 0:
                mean_x = x.mean(dim=dim).repeat(bs,1,1,1)
                std_x = x.std(dim=dim).repeat(bs,1,1,1)
            elif dim == 1:
                mean_x = x.mean(dim=dim).repeat(chl,1,1,1).permute(1,0,2,3)
                std_x = x.std(dim=dim).repeat(chl,1,1,1).permute(1,0,2,3)
            else:
                mean_x = x.mean(dim=dim).repeat(h,1,1,1).permute(1,2,3,0)
                std_x = x.std(dim=dim).repeat(h,1,1,1).permute(1,2,3,0)
            x = (x - mean_x) / (std_x + 1e-6)
    elif len(x.shape) == 2:
        bs = x.shape[0]
        chl = x.shape[1]
        if isinstance(dim, int):
            if dim == 0:
                mean_x = x.mean(dim=dim).repeat(bs,1)
                std_x = x.std(dim=dim).repeat(bs,1)
            elif dim == 1:
                mean_x = x.mean(dim=dim).repeat(chl,1).T
                std_x = x.std(dim=dim).repeat(chl,1).T
            x = (x - mean_x) / (std_x + 1e-6)
    return x
    
@dataclass
class EncodingDecodingConvLayer(IDynamicLayer):

    encoder: ISimpleUpdateFunction
    decoder: ISimpleUpdateFunction
    stepper: IStepSizer
    pool_idx: torch.tensor
    readout: torch.tensor
    
    @classmethod
    def get_partial_constructor(cls, encoder, decoder, stepper):
        def partial_constructor(hidden_shapes:  Sequence[int], params: LayerParams):
            return EncodingDecodingConvLayer(
                params=params,
                output= torch.zeros(hidden_shapes),
                potential = torch.zeros(hidden_shapes),
                encoder=encoder,
                decoder=decoder,
                stepper=stepper,
                pool_idx=None,
                readout=torch.rand(list(hidden_shapes[1:]) + [10])
            )
        return partial_constructor

    @classmethod
    def get_simple_constructor(cls, epsilons, quantizer, lambdas=None):

        stepper = create_step_sizer(epsilons)

        quantizer = create_quantizer(quantizer)
        if lambdas is None:
            encoder = quantizer
            decoder = IdentityFunction()
        else:
            lambda_stepper = create_step_sizer(lambdas)
            encoder = PredictiveEncoder(lambda_stepper=lambda_stepper, quantizer=quantizer)
            decoder = PredictiveDecoder(lambda_stepper=lambda_stepper)

        return cls.get_partial_constructor(encoder=encoder, decoder=decoder, stepper=stepper)

    def __call__(self, x_aft=None, x_fore=None, pressure = None, clamp = None, unpool_idx=None, scale=False) -> 'EncodingDecodingConvLayer':
        # Compare to SimpleLayerController.__call__
        if clamp is not None:
            potential = clamp
            decoder = self.decoder
            stepper = self.stepper
            potential
        else:
            conv_padding = self.params.w_aft[0].padding
            conv_kernel_size = self.params.w_aft[0].kernel_size
            conv_stride = self.params.w_aft[0].stride
            conv_dilation = self.params.w_aft[0].dilation
            pool_padding = self.params.w_aft[1].padding
            pool_kernel_size = self.params.w_aft[1].kernel_size
            pool_stride = self.params.w_aft[1].stride
            pool_dilation = self.params.w_aft[1].dilation
            if x_aft is not None: 
                _, _, h_in, w_in = x_aft.shape
            else:
                _, _, h_in, w_in = x_fore.shape
            h_out = (h_in + 2 * conv_padding[0] - conv_dilation[0]*(conv_kernel_size[0] - 1)-1)//conv_stride[0] + 1
            w_out = (w_in + 2 * conv_padding[1] - conv_dilation[1]*(conv_kernel_size[1] - 1)-1)//conv_stride[1] + 1
            h_out = (h_out + 2 * pool_padding - pool_dilation*(pool_kernel_size - 1)-1)//pool_stride + 1
            w_out = (w_out + 2 * pool_padding - pool_dilation*(pool_kernel_size - 1)-1)//pool_stride + 1
            n_samples = x_aft.shape[0] if x_aft is not None else x_fore.shape[0]
            incoming_signal = torch.zeros((n_samples, self.params.n_units, h_out, w_out)) # change shape
            if x_aft is not None:
                signal_aft = F.conv2d(x_aft, self.params.w_aft[0].weight, bias=None, 
                                            stride=self.params.w_aft[0].stride, padding=self.params.w_aft[0].padding, 
                                            dilation=self.params.w_aft[0].dilation, groups=self.params.w_aft[0].groups)
                
                signal_aft, self.pool_idx = F.max_pool2d(signal_aft, kernel_size=pool_kernel_size, stride=pool_stride, return_indices=True)
                signal_aft = normalize(signal_aft, dim=(2,3)) # l 0 c (0,1); 
                incoming_signal += signal_aft
                bias = None
            if x_fore is not None:
                if len(x_fore.shape) == 2:
                    x_fore = x_fore @ self.params.w_fore[0].weight 
                    channels_in = self.params.w_aft[0].weight.shape[0]
                    signal_fore = x_fore.reshape(x_fore.shape[0], channels_in, 
                                            int(math.sqrt(x_fore.shape[1]/channels_in)), 
                                            int(math.sqrt(x_fore.shape[1]/channels_in)))
                else:
                    h = h_out - self.params.w_fore[0].kernel_size[0] + 1 + 2 * self.params.w_fore[0].padding[0]
                    unpool_size = (n_samples, self.params.w_fore[0].weight.shape[0], h,h)
                    if unpool_idx is None:
                        unpool_idx = torch.zeros_like(x_fore, dtype=torch.int64)
                    x_fore = F.max_unpool2d(x_fore, unpool_idx, kernel_size=pool_kernel_size, stride=pool_stride, output_size=unpool_size)
                    # norm
                    signal_fore = F.conv_transpose2d(x_fore, self.params.w_fore[0].weight, padding=self.params.w_fore[0].padding)
                    signal_fore = normalize(signal_fore, dim=(2,3))
                incoming_signal += signal_fore
            decoder, input_pressure = self.decoder(incoming_signal)
            # if bias is not None:
            #     input_pressure = input_pressure + bias
            total_pressure = drho(self.potential)*input_pressure
            if pressure is not None:  # Now we apply any external pressures
                total_pressure += pressure
            stepper, eps = self.stepper(total_pressure)
            p = (1-eps)*self.potential + eps * total_pressure
            potential = torch.clamp(p, 0, 1)  # Euler integration with clipping to possible range
            del incoming_signal, total_pressure, input_pressure
            
        post_potential = torch.clamp(potential, 0, 1)
        # self.encoder.quantizer.thresh = 0.6
        encoder, output = self.encoder(post_potential)
        ret_layer = EncodingDecodingConvLayer(
            potential=potential,
            params=self.params,
            output=output,
            encoder=encoder,
            decoder=decoder,
            stepper=stepper,
            pool_idx=self.pool_idx,
            readout=self.readout
        )
        del post_potential, potential, output, encoder, decoder, stepper
        return ret_layer
