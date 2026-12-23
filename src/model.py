import numpy as np
import torch
import torch.nn as nn


class PReLUc(nn.Module):
    """Per-neuron (per-channel) PReLU, slope init 0.25."""

    def __init__(self, c, dims):
        super().__init__()
        self.a = nn.Parameter(torch.full((c,) + (1,) * dims, 0.25))

    def forward(self, x):
        return torch.where(x >= 0, x, self.a.to(x.dtype) * x)


class SwishB(nn.Module):
    """x * sigmoid(beta * x), beta learnable per neuron, init 1."""

    def __init__(self, c, dims):
        super().__init__()
        self.beta = nn.Parameter(torch.ones((c,) + (1,) * dims))

    def forward(self, x):
        return x * torch.sigmoid(self.beta.to(x.dtype) * x)


class Rational(nn.Module):
    """Per-neuron rational activation P5(x) / (1 + |b1 x + ... + b4 x^4|) (Pade-activation-unit style, safe denominator).

    Numerator initialised to the degree-5 least-squares polynomial fit of ReLU on [-3, 3]; denominator coefficients 0.
    """

    def __init__(self, c, dims):
        super().__init__()
        xs = np.linspace(-3, 3, 601)
        coef = np.polynomial.polynomial.polyfit(xs, np.maximum(xs, 0), 5)
        self.a = nn.Parameter(torch.tensor(coef, dtype=torch.float32).repeat(c, 1))   # (c, 6)
        self.b = nn.Parameter(torch.zeros(c, 4))
        self.dims = dims

    def forward(self, x):
        shape = (1, -1) + (1,) * self.dims
        xf = x.float()
        num = sum(self.a[:, k].view(shape) * xf**k for k in range(6))
        den = 1 + torch.abs(sum(self.b[:, k].view(shape) * xf ** (k + 1) for k in range(4)))
        return (num / den).to(x.dtype)


def act(kind, c, dims):
    return {"relu": lambda: nn.ReLU(inplace=True), "gelu": lambda: nn.GELU(), "prelu": lambda: PReLUc(c, dims),
            "swish_b": lambda: SwishB(c, dims), "rational": lambda: Rational(c, dims)}[kind]()


ARMS = {k: k for k in ("relu", "gelu", "prelu", "swish_b")}   # "rational" was dropped, see README section 2.9


def conv_block(cin, cout, pool, kind):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), act(kind, cout, 2)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Same small CNN as E000001-E000003 with the activation of every conv block and head layer under test."""

    def __init__(self, arm, init_mult=1.0, width=256):
        super().__init__()
        k = arm
        self.trunk = nn.Sequential(*conv_block(3, 64, False, k), *conv_block(64, 64, True, k),
                                   *conv_block(64, 128, True, k), *conv_block(128, 128, True, k),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        def hl(i, o):
            lin = nn.Linear(i, o)
            nn.init.normal_(lin.weight, std=init_mult / i**0.5); nn.init.zeros_(lin.bias)
            return nn.Sequential(lin, nn.BatchNorm1d(o), act(k, o, 0))
        self.head = nn.Sequential(hl(128, width), hl(width, width))
        self.classifier = nn.Linear(width, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))
