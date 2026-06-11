"""Unit tests for the BernoulliRBM core."""

import numpy as np
import pytest

from rbm_classifier.rbm import BernoulliRBM, RBMConfig, sigmoid


def test_sigmoid_stable_and_correct():
    x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    s = sigmoid(x)
    assert np.all(np.isfinite(s))
    assert s[2] == pytest.approx(0.5)
    assert s[0] == pytest.approx(0.0, abs=1e-12)
    assert s[4] == pytest.approx(1.0, abs=1e-12)


def _toy_data(n=200, seed=0):
    """Two binary prototypes plus bit-flip noise."""
    rng = np.random.default_rng(seed)
    protos = np.array(
        [[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=float
    )
    X = protos[rng.integers(0, 2, size=n)]
    flips = rng.random(X.shape) < 0.05
    return np.abs(X - flips)


def test_fit_reduces_reconstruction_error():
    X = _toy_data()
    rbm = BernoulliRBM(
        n_visible=8,
        config=RBMConfig(n_hidden=16, n_epochs=40, learning_rate=0.1, seed=0),
    )
    rbm.fit(X)
    errs = rbm.reconstruction_errors_
    assert len(errs) == 40
    assert errs[-1] < errs[0]
    assert errs[-1] < 0.08


def test_transform_shape_and_range():
    X = _toy_data(n=50)
    rbm = BernoulliRBM(n_visible=8, config=RBMConfig(n_hidden=12, n_epochs=5))
    rbm.fit(X)
    H = rbm.transform(X)
    assert H.shape == (50, 12)
    assert H.min() >= 0.0 and H.max() <= 1.0


def test_reconstruct_shape_and_range():
    X = _toy_data(n=20)
    rbm = BernoulliRBM(n_visible=8, config=RBMConfig(n_hidden=12, n_epochs=5))
    rbm.fit(X)
    R = rbm.reconstruct(X)
    assert R.shape == X.shape
    assert R.min() >= 0.0 and R.max() <= 1.0


def test_free_energy_lower_for_training_like_data():
    """After training, data-like vectors should have lower free energy
    than random noise vectors (i.e. higher probability under the model)."""
    X = _toy_data(n=300, seed=1)
    rbm = BernoulliRBM(
        n_visible=8,
        config=RBMConfig(n_hidden=16, n_epochs=60, learning_rate=0.1, seed=1),
    )
    rbm.fit(X)
    rng = np.random.default_rng(2)
    noise = (rng.random((300, 8)) < 0.5).astype(float)
    assert rbm.free_energy(X[:300]).mean() < rbm.free_energy(noise).mean()


def test_input_validation():
    rbm = BernoulliRBM(n_visible=8)
    with pytest.raises(ValueError):
        rbm.fit(np.ones((10, 5)))  # wrong width
    with pytest.raises(ValueError):
        rbm.fit(np.full((10, 8), 2.0))  # out of [0, 1]


def test_determinism_with_seed():
    X = _toy_data(n=60)
    r1 = BernoulliRBM(8, RBMConfig(n_hidden=10, n_epochs=5, seed=7)).fit(X)
    r2 = BernoulliRBM(8, RBMConfig(n_hidden=10, n_epochs=5, seed=7)).fit(X)
    assert np.allclose(r1.W, r2.W)
