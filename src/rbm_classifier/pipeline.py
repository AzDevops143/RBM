"""End-to-end pipeline: features -> [0,1] scaling -> RBM -> classifier.

For each modality the pipeline:

  1. builds the dataset (feature matrix X, labels y)
  2. splits into stratified train and test sets
  3. min-max scales features to [0, 1] (fit on train only)
  4. pretrains a Bernoulli RBM unsupervised on the training features
  5. maps both splits through the RBM hidden layer
  6. trains logistic regression on the hidden representation
  7. evaluates against a raw-feature logistic regression baseline

The comparison against the baseline is what makes the experiment honest:
it shows what the RBM representation adds (or does not add) on top of
the hand-crafted features.
"""

from __future__ import annotations

import dataclasses
import json
import time
from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .data import audio, text, video, xml_data
from .rbm import BernoulliRBM, RBMConfig

DatasetFn = Callable[..., Tuple[np.ndarray, np.ndarray]]

MODALITIES: Dict[str, Dict] = {
    "audio": {"make": audio.make_dataset, "classes": audio.CLASS_NAMES},
    "video": {"make": video.make_dataset, "classes": video.CLASS_NAMES},
    "xml": {"make": xml_data.make_dataset, "classes": xml_data.CLASS_NAMES},
    "text": {"make": text.make_dataset, "classes": text.CLASS_NAMES},
}


@dataclasses.dataclass
class ModalityResult:
    modality: str
    n_features: int
    n_hidden: int
    n_train: int
    n_test: int
    rbm_accuracy: float
    rbm_macro_f1: float
    baseline_accuracy: float
    baseline_macro_f1: float
    final_reconstruction_mse: float
    confusion: list
    class_names: list
    seconds: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def run_modality(
    name: str,
    n_per_class: int = 80,
    n_hidden: int = 96,
    n_epochs: int = 30,
    seed: int = 42,
    verbose: bool = False,
) -> ModalityResult:
    """Run the full pipeline for one modality and return metrics."""
    if name not in MODALITIES:
        raise KeyError(f"Unknown modality '{name}'. Choose from {list(MODALITIES)}.")

    t0 = time.time()
    spec = MODALITIES[name]
    X, y = spec["make"](n_per_class=n_per_class)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    scaler = MinMaxScaler()
    # Clip both splits: the scaler can overshoot [0, 1] by floating point
    # epsilon on train, and test values may fall outside the train range.
    X_train_s = np.clip(scaler.fit_transform(X_train), 0.0, 1.0)
    X_test_s = np.clip(scaler.transform(X_test), 0.0, 1.0)

    config = RBMConfig(n_hidden=n_hidden, n_epochs=n_epochs, seed=seed)
    rbm = BernoulliRBM(n_visible=X_train_s.shape[1], config=config)
    rbm.fit(X_train_s, verbose=verbose)

    H_train = rbm.transform(X_train_s)
    H_test = rbm.transform(X_test_s)

    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(H_train, y_train)
    y_pred = clf.predict(H_test)

    baseline = LogisticRegression(max_iter=2000, random_state=seed)
    baseline.fit(X_train_s, y_train)
    y_base = baseline.predict(X_test_s)

    return ModalityResult(
        modality=name,
        n_features=int(X.shape[1]),
        n_hidden=n_hidden,
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        rbm_accuracy=float(accuracy_score(y_test, y_pred)),
        rbm_macro_f1=float(f1_score(y_test, y_pred, average="macro")),
        baseline_accuracy=float(accuracy_score(y_test, y_base)),
        baseline_macro_f1=float(f1_score(y_test, y_base, average="macro")),
        final_reconstruction_mse=float(rbm.reconstruction_errors_[-1]),
        confusion=confusion_matrix(y_test, y_pred).tolist(),
        class_names=list(spec["classes"]),
        seconds=round(time.time() - t0, 2),
    )


def run_all(
    n_per_class: int = 80,
    n_hidden: int = 96,
    n_epochs: int = 30,
    seed: int = 42,
    verbose: bool = False,
) -> Dict[str, ModalityResult]:
    """Run every modality and return a name -> result mapping."""
    return {
        name: run_modality(
            name,
            n_per_class=n_per_class,
            n_hidden=n_hidden,
            n_epochs=n_epochs,
            seed=seed,
            verbose=verbose,
        )
        for name in MODALITIES
    }


def results_to_json(results: Dict[str, ModalityResult]) -> str:
    return json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2)
