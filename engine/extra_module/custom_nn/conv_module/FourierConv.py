"""FourierConv block used by GLIM-Neck."""

import numpy as np
import torch
import torch.nn as nn
import torch.fft

from engine.extra_module.ultralytics_nn.conv import Conv


def complexinit(weights_real, weights_imag, criterion):
    output_chs, input_chs, _, _ = weights_real.shape
    fan_in = input_chs
    fan_out = output_chs
    if criterion == 'glorot':
        s = 1.0 / np.sqrt(fan_in + fan_out) / 4.0
    elif criterion == 'he':
        s = 1.0 / np.sqrt(fan_in) / 4.0
    else:
        raise ValueError('Invalid criterion: ' + criterion)

    rng = np.random.RandomState()
    kernel_shape = weights_real.shape
    modulus = rng.rayleigh(scale=s, size=kernel_shape)
    phase = rng.uniform(low=-np.pi, high=np.pi, size=kernel_shape)
    weight_real = modulus * np.cos(phase)
    weight_imag = modulus * np.sin(phase)
    weights_real.data = torch.tensor(weight_real, dtype=weights_real.dtype)
    weights_imag.data = torch.tensor(weight_imag, dtype=weights_imag.dtype)


class DeepSparse(nn.Module):
    def __init__(self, input_chs, size, init='he'):
        super().__init__()
        h, w = size
        self.weights_real = nn.Parameter(torch.empty(1, input_chs, h, int(w // 2 + 1)))
        self.weights_imag = nn.Parameter(torch.empty(1, input_chs, h, int(w // 2 + 1)))
        complexinit(self.weights_real, self.weights_imag, init)
        self.size = size

    def forward(self, x):
        original_dtype = x.dtype
        x = x.float()
        x = torch.fft.rfftn(x, dim=(-2, -1), norm=None)
        x_real, x_imag = x.real, x.imag
        y_real = torch.mul(x_real, self.weights_real) - torch.mul(x_imag, self.weights_imag)
        y_imag = torch.mul(x_real, self.weights_imag) + torch.mul(x_imag, self.weights_real)
        x = torch.fft.irfftn(torch.complex(y_real, y_imag), s=self.size, dim=(-2, -1), norm=None)
        return x.to(original_dtype)


class FourierConv(nn.Module):
    def __init__(self, inc, ouc, size, s=1, act=True):
        super().__init__()
        self.deepsparse = DeepSparse(inc, size if s == 1 else [i * 2 for i in size])
        self.conv = Conv(inc, ouc, 1 if s == 1 else 3, s=s, act=act)

    def forward(self, x):
        return self.conv(self.deepsparse(x))


__all__ = ["DeepSparse", "FourierConv"]
