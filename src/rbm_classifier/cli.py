"""Command-line entry point.

Examples:
    python -m rbm_classifier.cli --modality all
    python -m rbm_classifier.cli --modality audio --epochs 50 --hidden 128
    python -m rbm_classifier.cli --modality all --output results/report.json
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from .pipeline import MODALITIES, results_to_json, run_all, run_modality


def _print_result(r) -> None:
    print(f"\n=== {r.modality.upper()} ===")
    print(f"  features: {r.n_features}  hidden units: {r.n_hidden}")
    print(f"  train/test: {r.n_train}/{r.n_test}  time: {r.seconds}s")
    print(f"  final reconstruction MSE: {r.final_reconstruction_mse:.5f}")
    print(
        f"  RBM + LogReg   accuracy: {r.rbm_accuracy:.4f}  "
        f"macro F1: {r.rbm_macro_f1:.4f}"
    )
    print(
        f"  Raw  + LogReg  accuracy: {r.baseline_accuracy:.4f}  "
        f"macro F1: {r.baseline_macro_f1:.4f}"
    )
    print(f"  classes: {r.class_names}")
    print("  confusion matrix (rows = true, cols = predicted):")
    for row in r.confusion:
        print("    " + "  ".join(f"{v:4d}" for v in row))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="RBM-based classification of audio, video, XML and text."
    )
    parser.add_argument(
        "--modality",
        default="all",
        choices=["all", *MODALITIES.keys()],
        help="Which dataset to run (default: all).",
    )
    parser.add_argument("--samples", type=int, default=80, help="Samples per class.")
    parser.add_argument("--hidden", type=int, default=96, help="RBM hidden units.")
    parser.add_argument("--epochs", type=int, default=30, help="RBM training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    parser.add_argument("--verbose", action="store_true", help="Per-epoch logging.")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Exit non-zero if any modality scores below this (useful in CI).",
    )
    args = parser.parse_args(argv)

    if args.modality == "all":
        results = run_all(
            n_per_class=args.samples,
            n_hidden=args.hidden,
            n_epochs=args.epochs,
            seed=args.seed,
            verbose=args.verbose,
        )
    else:
        results = {
            args.modality: run_modality(
                args.modality,
                n_per_class=args.samples,
                n_hidden=args.hidden,
                n_epochs=args.epochs,
                seed=args.seed,
                verbose=args.verbose,
            )
        }

    for r in results.values():
        _print_result(r)

    if args.output:
        path = pathlib.Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(results_to_json(results))
        print(f"\nJSON report written to {path}")

    if args.min_accuracy is not None:
        failing = {
            k: r.rbm_accuracy
            for k, r in results.items()
            if r.rbm_accuracy < args.min_accuracy
        }
        if failing:
            print(f"\nFAIL: below min accuracy {args.min_accuracy}: {failing}")
            return 1
        print(f"\nAll modalities at or above min accuracy {args.min_accuracy}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
