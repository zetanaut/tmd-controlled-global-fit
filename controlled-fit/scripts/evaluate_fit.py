"""Evaluate the two neural boundary factors and the soft CS kernel from a released fit."""
import argparse
from pathlib import Path

import numpy as np

FLAVORS = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
KNOTS = np.r_[np.expm1(np.linspace(0, np.log(65), 65)),
              [96, 128, 256, 512, 1024, 2048, 4096, 8192, 12288]] ** 2


class Parameters:
    def __init__(self, theta):
        self.theta = np.asarray(theta, dtype=float)
        if self.theta.shape != (1570,) or not np.isfinite(self.theta).all():
            raise ValueError("Expected 1,570 finite parameters")
        self.offset = 0

    def take(self, *shape):
        end = self.offset + int(np.prod(shape))
        value = self.theta[self.offset:end].reshape(shape)
        self.offset = end
        return value

    def linear(self, size_in, size_out):
        weights, bias = self.take(size_out, size_in), self.take(size_out)
        return lambda x: x @ weights.T + bias


def radial(b):
    s = b ** 2
    v = s / (1 + s)
    return np.stack((v, v ** 2, v * (1 - v), np.log1p(s)), axis=-1)


class Boundary:
    def __init__(self, parameters, outgoing):
        self.width = parameters.take(30 if outgoing else 10)
        self.flavor = parameters.take(10, 4)
        self.hadron = parameters.take(3, 3) if outgoing else None
        self.condition1 = parameters.linear(10 if outgoing else 7, 12)
        self.condition2 = parameters.linear(12, 12)
        self.radial = parameters.linear(4, 8)
        self.linear1 = parameters.linear(8, 8)
        self.linear2 = parameters.linear(8, 8)
        self.modulate = parameters.linear(12, 16)
        self.delta = parameters.linear(12, 1)
        self.shape = parameters.linear(8, 1)

    def __call__(self, b, fraction, pid, hadron=0):
        b = np.asarray(b, dtype=float)
        if not 0 < fraction < 1 or np.any(b < 0) or not np.isfinite(b).all():
            raise ValueError("Supply nonnegative finite b and a fraction strictly between 0 and 1")
        i = FLAVORS.index(pid)
        features = np.r_[2*fraction-1, np.log(fraction), np.log1p(-fraction), self.flavor[i]]
        if self.hadron is not None:
            if hadron not in (0, 1, 2):
                raise ValueError("Hadron index must be 0, 1 or 2")
            features = np.r_[features, self.hadron[hadron]]
            i += 10 * hadron
        c = np.tanh(self.condition2(np.tanh(self.condition1(features))))
        gamma, beta = np.split(np.tanh(self.modulate(c)), 2)
        basis = radial(np.sqrt(KNOTS))
        h = np.tanh(self.radial(basis))
        h = np.tanh(h + self.linear2((1+gamma)*np.tanh(self.linear1(h)) + beta))
        rates = np.logaddexp(0, self.width[i]+self.delta(c)[0]+basis[:, 0]*self.shape(h)[:, 0])
        if self.hadron is None:
            if abs(pid) <= 3:
                lo, hi = KNOTS[np.searchsorted(KNOTS, [64., 256.])]
                rates = np.maximum(rates, np.clip((KNOTS-lo)/(hi-lo), 0, 1)/16**2)
            rates += {1:.16, 2:.16, 3:.32}.get(pid, 0.)*KNOTS/(4+KNOTS)
        # Exact integral of a linear rate in b²; constant rate beyond the final knot.
        area = np.r_[0., np.cumsum(.5*(rates[:-1]+rates[1:])*np.diff(KNOTS))]
        slope = np.r_[np.diff(rates)/np.diff(KNOTS), 0.]
        t = b*b
        j = np.searchsorted(KNOTS, t, side="right") - 1
        dt = t-KNOTS[j]
        return np.exp(-(area[j]+dt*(rates[j]+.5*dt*slope[j])))


class Fit:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            p = Parameters(checkpoint["theta"])
        self.incoming = Boundary(p, False)
        self.outgoing = Boundary(p, True)
        self.hidden, self.output = p.linear(4, 12), p.linear(12, 1)
        assert p.offset == len(p.theta)

    def kernel(self, b):
        b = np.asarray(b, dtype=float)
        if np.any(b < 0) or not np.isfinite(b).all():
            raise ValueError("Supply nonnegative finite b")
        basis = radial(b)
        return basis[..., 0] * self.output(np.tanh(self.hidden(basis)))[..., 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--x", type=float, default=.2538812)
    parser.add_argument("--z", type=float, default=.334425)
    parser.add_argument("--pid", type=int, choices=FLAVORS, default=2)
    parser.add_argument("--b", type=float, nargs="+", default=[0., 1., 2., 4.])
    args = parser.parse_args()
    model = Fit(args.checkpoint)
    print("b_GeV_inv,incoming_F_NP,pion_plus_F_NP,K_NP")
    for b in args.b:
        print(f"{b:g},{model.incoming(b,args.x,args.pid):.9g},"
              f"{model.outgoing(b,args.z,args.pid):.9g},{model.kernel(b):.9g}")
