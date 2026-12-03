import torch
from abc import abstractmethod
from typing import NamedTuple, Optional, Tuple
from dataclasses import dataclass
import torch

def rho(x):
    return torch.clamp(x, 0, 1)

def drho(x):
    return ((x>=0) * (x<=1)).float()

class PropDirectionOptions:

    FORWARD = 'forward'
    BACKWARD = 'backward'
    NEUTRAL = 'neutral'
    FASTFORWARD = 'fast-forward'
    SWAP = 'swap'


class ISimpleUpdateFunction(object):

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> Tuple['ISimpleUpdateFunction', torch.Tensor]:
        pass


class LayerParams(NamedTuple):
    w_fore: Optional[torch.Tensor] = None
    w_aft: Optional[torch.Tensor] = None
    b: Optional[torch.Tensor] = None

    @property
    def n_units(self):
        # For linear layers use the n_unit as number of bias
        if self.w_aft is not None:
            # First n-1 layers
            # if self.b is not None and len(self.w_fore[0].weight.shape) == 2:
            #     # if linear layer
            #     units = len(self.b)
            # else:
                # if convolutional layer
            units = self.w_aft[0].weight.shape[0]
        else:
            # Last layer
            # if self.b is not None and len(self.w_aft[0].weight.shape) == 2:
            #     # if linear layer
            #     units = len(self.b)
            # else:
                # if convolutional layer
            units = self.w_fore[0].weight.shape[1]
        return units
        # if self.b is not None:
        #     units = len(self.b) # have to add bias for this TODO
        # else: 
        #     if self.w_fore is not None:
        #         units = self.w_fore[0].weight.shape[1]
        #     else:
        #         units = self.w_aft[0].weight.shape[0]
        # print(units)
        # return units


@dataclass
class IDynamicLayer(object):
    params: LayerParams  # Parameters (weight, biases)
    output: torch.Tensor  # The last output produced by the layer
    potential: torch.Tensor  # The Potential (i.e. "value") of the neuron.

    @abstractmethod
    def __call__(self, x_aft=None, x_fore=None, pressure = None, clamp = None) -> 'IDynamicLayer':
        pass


@dataclass
class SimpleLayerController(IDynamicLayer):

    epsilon: float

    @staticmethod
    def get_partial_constructor(epsilon):
        def partial_constructor(n_samples: int, params: LayerParams):
            return SimpleLayerController(
                params=params,
                output=torch.zeros((n_samples, params.n_units)),
                potential = torch.zeros((n_samples, params.n_units)),
                epsilon=epsilon
            )
        return partial_constructor

    def __call__(self, x_aft=None, x_fore=None, pressure = None, clamp = None):

        if clamp is not None:
            potential = clamp
        else:
            n_samples = x_aft.shape[0] if x_aft is not None else x_fore.shape[0]

            input_pressure = torch.zeros((n_samples, self.params.n_units))
            if self.params.b is not None:
                input_pressure += self.params.b
            if x_aft is not None:
                input_pressure += torch.mm(x_aft, self.params.w_aft)
            if x_fore is not None:
                input_pressure += torch.mm(x_fore, self.params.w_fore)

            de_ds = self.potential - drho(self.potential)*input_pressure
            if pressure is not None:  # Now we apply any external pressures
                de_ds -= pressure
            potential = torch.clamp(self.potential - self.epsilon * de_ds, 0, 1)  # Euler integration with clipping to possible range
        output = rho(potential)

        return SimpleLayerController(
            epsilon=self.epsilon,
            params = self.params,
            potential = potential,
            output = output
        )
