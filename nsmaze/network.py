"""Fixed-topology Elman network, as in Gomes et al. (2015): 10 inputs, 10 hidden
units with recurrent context, 2 outputs. That gives 10*(10+10) + 10 + 2*10 + 2 = 232
weights, matching the chromosome length they report.
"""
import numpy as np

from .maze import N_INPUTS, N_OUTPUTS


def n_weights(n_in=N_INPUTS, n_hidden=10, n_out=N_OUTPUTS):
    return n_hidden * (n_in + n_hidden) + n_hidden + n_out * n_hidden + n_out


class ElmanPopulation:
    """Holds one weight vector per robot and runs them all in parallel."""

    def __init__(self, genomes, n_in=N_INPUTS, n_hidden=10, n_out=N_OUTPUTS):
        g = np.asarray(genomes, dtype=float)
        self.n, self.h = len(g), n_hidden
        i = 0

        def take(*shape):
            nonlocal i
            size = int(np.prod(shape))
            block = g[:, i:i + size].reshape(self.n, *shape)
            i += size
            return block

        self.w_in = take(n_hidden, n_in)
        self.w_ctx = take(n_hidden, n_hidden)
        self.b_h = take(n_hidden)
        self.w_out = take(n_out, n_hidden)
        self.b_out = take(n_out)
        assert i == g.shape[1], f"expected {i} weights, got {g.shape[1]}"
        self.reset()

    def reset(self):
        self.context = np.zeros((self.n, self.h))

    def step(self, inputs):
        pre = (np.einsum("nhi,ni->nh", self.w_in, inputs)
               + np.einsum("nhk,nk->nh", self.w_ctx, self.context) + self.b_h)
        self.context = np.tanh(pre)
        out = np.einsum("noh,nh->no", self.w_out, self.context) + self.b_out
        return 1.0 / (1.0 + np.exp(-out))   # sigmoid, so (output - 0.5) is in [-0.5, 0.5]
