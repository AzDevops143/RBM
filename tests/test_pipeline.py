"""Integration tests: full pipeline per modality, plus the CLI."""

import json

import pytest

from rbm_classifier.cli import main
from rbm_classifier.pipeline import MODALITIES, run_modality


@pytest.mark.parametrize("modality", list(MODALITIES.keys()))
def test_pipeline_learns_each_modality(modality):
    """With modest settings every modality should be clearly above the
    33 percent random-guess level for three classes."""
    result = run_modality(
        modality, n_per_class=40, n_hidden=64, n_epochs=15, seed=0
    )
    assert result.rbm_accuracy >= 0.75, (
        f"{modality}: accuracy {result.rbm_accuracy:.3f} too low"
    )
    assert 0.0 <= result.rbm_macro_f1 <= 1.0
    assert len(result.confusion) == len(result.class_names)


def test_cli_writes_json_report(tmp_path):
    out = tmp_path / "report.json"
    code = main(
        [
            "--modality",
            "text",
            "--samples",
            "30",
            "--epochs",
            "10",
            "--hidden",
            "48",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text())
    assert "text" in report
    assert "rbm_accuracy" in report["text"]


def test_cli_min_accuracy_gate_fails_when_unreachable(tmp_path):
    code = main(
        [
            "--modality",
            "text",
            "--samples",
            "20",
            "--epochs",
            "3",
            "--min-accuracy",
            "1.01",  # impossible threshold
        ]
    )
    assert code == 1
