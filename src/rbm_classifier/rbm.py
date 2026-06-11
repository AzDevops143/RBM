"""Bernoulli-Bernoulli Restricted Boltzmann Machine trained with CD-k.

The RBM is an energy-based generative model over visible units v and
hidden units h. Visible inputs are expected to lie in [0, 1] and are
interpreted as Bernoulli probabilities.

Energy:        E(v, h) = -a^T v - b^T h - v^T W h
Conditionals:  P(h_j = 1 | v) = sigmoid(b_j + v^T W[:, j])
               P(v_i = 1 | h) = sigmoid(a_i + W[i, :] h)

Training maximises the data log-likelihood; the intractable model
expectation in the gradient is approximated with k steps of Gibbs
sampling (Contrastive Divergence, Hinton 2002).
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclasses.dataclass
class RBMConfig:
    """Hyperparameters for the RBM."""

    n_hidden: int = 128
    learning_rate: float = 0.05
    n_epochs: int = 30
    batch_size: int = 32
    cd_k: int = 1
    momentum: float = 0.5
    final_momentum: float = 0.9
    momentum_switch_epoch: int = 5
    weight_decay: float = 1e-4
    seed: int = 0


class BernoulliRBM:
    """Restricted Boltzmann Machine with binary visible and hidden units."""

    def __init__(self, n_visible: int, config: Optional[RBMConfig] = None):
        self.config = config or RBMConfig()
        self.n_visible = n_visible
        self.n_hidden = self.config.n_hidden
        self.rng = np.random.default_rng(self.config.seed)

        # Small Gaussian init for weights (Hinton's practical guide),
        # zero biases.
        self.W = self.rng.normal(0.0, 0.01, size=(n_visible, self.n_hidden))
        self.a = np.zeros(n_visible)        # visible bias
        self.b = np.zeros(self.n_hidden)    # hidden bias

        self._dW = np.zeros_like(self.W)
        self._da = np.zeros_like(self.a)
        self._db = np.zeros_like(self.b)

        self.reconstruction_errors_: List[float] = []

    # ------------------------------------------------------------------
    # Conditional distributions
    # ------------------------------------------------------------------
    def hidden_probs(self, v: np.ndarray) -> np.ndarray:
        """P(h = 1 | v) for a batch of visible vectors."""
        return sigmoid(v @ self.W + self.b)

    def visible_probs(self, h: np.ndarray) -> np.ndarray:
        """P(v = 1 | h) for a batch of hidden vectors."""
        return sigmoid(h @ self.W.T + self.a)

    def sample(self, probs: np.ndarray) -> np.ndarray:
        """Sample Bernoulli states from probabilities."""
        return (self.rng.random(probs.shape) < probs).astype(np.float64)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _cd_step(self, v0: np.ndarray, lr: float, momentum: float) -> float:
        """One Contrastive Divergence update on a minibatch.

        Returns the mean squared reconstruction error of the batch.
        """
        cfg = self.config
        n = v0.shape[0]

        # Positive phase: data-driven statistics.
        ph0 = self.hidden_probs(v0)
        pos_assoc = v0.T @ ph0

        # Negative phase: k steps of block Gibbs sampling.
        h = self.sample(ph0)
        for _ in range(cfg.cd_k):
            pv = self.visible_probs(h)
            v = self.sample(pv)
            ph = self.hidden_probs(v)
            h = self.sample(ph)
        neg_assoc = v.T @ ph

        # Gradient estimates (per-sample average) with momentum and
        # L2 weight decay on W only.
        grad_W = (pos_assoc - neg_assoc) / n - cfg.weight_decay * self.W
        grad_a = (v0 - v).mean(axis=0)
        grad_b = (ph0 - ph).mean(axis=0)

        self._dW = momentum * self._dW + lr * grad_W
        self._da = momentum * self._da + lr * grad_a
        self._db = momentum * self._db + lr * grad_b

        self.W += self._dW
        self.a += self._da
        self.b += self._db

        return float(np.mean((v0 - pv) ** 2))

    def fit(self, X: np.ndarray, verbose: bool = False) -> "BernoulliRBM":
        """Train the RBM on data X with values in [0, 1]."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_visible:
            raise ValueError(
                f"Expected X of shape (n, {self.n_visible}), got {X.shape}"
            )
        if X.min() < 0.0 or X.max() > 1.0:
            raise ValueError("RBM inputs must be scaled to [0, 1].")

        cfg = self.config
        n = X.shape[0]
        for epoch in range(cfg.n_epochs):
            momentum = (
                cfg.momentum
                if epoch < cfg.momentum_switch_epoch
                else cfg.final_momentum
            )
            order = self.rng.permutation(n)
            errs = []
            for start in range(0, n, cfg.batch_size):
                batch = X[order[start : start + cfg.batch_size]]
                errs.append(self._cd_step(batch, cfg.learning_rate, momentum))
            epoch_err = float(np.mean(errs))
            self.reconstruction_errors_.append(epoch_err)
            if verbose:
                print(
                    f"  epoch {epoch + 1:3d}/{cfg.n_epochs} "
                    f"reconstruction MSE = {epoch_err:.5f}"
                )
        return self

    # ------------------------------------------------------------------
    # Inference utilities
    # ------------------------------------------------------------------
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map data to hidden-unit activation probabilities (features)."""
        X = np.asarray(X, dtype=np.float64)
        return self.hidden_probs(X)

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """One up-down pass: v -> P(h|v) -> P(v|h)."""
        return self.visible_probs(self.hidden_probs(np.asarray(X, np.float64)))

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """F(v) = -a^T v - sum_j softplus(b_j + v^T W[:, j])."""
        v = np.asarray(v, dtype=np.float64)
        wx_b = v @ self.W + self.b
        # Stable softplus.
        softplus = np.logaddexp(0.0, wx_b)
        return -(v @ self.a) - softplus.sum(axis=1)
