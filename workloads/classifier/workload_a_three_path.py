#!/usr/bin/env python3
"""Three-path Workload A analysis for Prometheus Softmax."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from speech_commands_workload_a import (
    LABELS_35,
    Q16,
    quantize_logits_q16,
    softmax_fp,
    software_softmax_q16_pwl_recip_one,
    software_softmax_q16_taylor_shift_one,
    threshold_curve,
)


def classifier_root() -> Path:
    return Path(__file__).resolve().parent


def load_paths(root: Path) -> List[str]:
    return (root / "cache" / "paths_test.txt").read_text(encoding="utf-8").splitlines()


def write_coprocessor_input_csv(root: Path, logits_q16: np.ndarray, labels: np.ndarray) -> Path:
    path = root / "cache" / "workload_a_coprocessor_inputs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "label_id", *[f"logit_q16_{i}" for i in range(logits_q16.shape[1])]])
        for i, row in enumerate(logits_q16):
            writer.writerow([i, int(labels[i]), *[int(v) for v in row]])
    return path


def compute_fp_and_software(root: Path) -> Dict[str, object]:
    artifact_dir = root / "artifacts"
    logits = np.load(artifact_dir / "workload_a_test_logits.npy")
    labels = np.load(artifact_dir / "workload_a_test_labels.npy")
    paths = load_paths(root)
    logits_q16_path = artifact_dir / "workload_a_test_logits_q16.npy"
    if logits_q16_path.exists():
        logits_q16 = np.load(logits_q16_path)
        sat_count = 0
    else:
        logits_q16, sat_count = quantize_logits_q16(logits)
        np.save(logits_q16_path, logits_q16.astype(np.int32))

    probs_fp = softmax_fp(logits)
    fp_argmax = probs_fp.argmax(axis=1)
    fp_max = probs_fp.max(axis=1)

    software_probs_q16 = np.stack([software_softmax_q16_taylor_shift_one(row) for row in logits_q16])
    software_argmax = software_probs_q16.argmax(axis=1)
    software_max = software_probs_q16.max(axis=1).astype(np.float64) / Q16
    software_sum = software_probs_q16.sum(axis=1).astype(np.float64) / Q16

    matched_probs_q16 = np.stack([software_softmax_q16_pwl_recip_one(row) for row in logits_q16])
    matched_argmax = matched_probs_q16.argmax(axis=1)
    matched_max = matched_probs_q16.max(axis=1).astype(np.float64) / Q16
    matched_sum = matched_probs_q16.sum(axis=1).astype(np.float64) / Q16

    np.save(artifact_dir / "workload_a_test_software_probs_q16.npy", software_probs_q16.astype(np.int32))
    np.save(artifact_dir / "workload_a_test_matched_pwl_probs_q16.npy", matched_probs_q16.astype(np.int32))
    input_csv = write_coprocessor_input_csv(root, logits_q16.astype(np.int32), labels.astype(np.int64))

    return {
        "logits": logits,
        "labels": labels,
        "paths": paths,
        "logits_q16": logits_q16,
        "q16_saturation_count": sat_count,
        "fp_argmax": fp_argmax,
        "fp_max": fp_max,
        "software_argmax": software_argmax,
        "software_max": software_max,
        "software_sum": software_sum,
        "matched_argmax": matched_argmax,
        "matched_max": matched_max,
        "matched_sum": matched_sum,
        "input_csv": input_csv,
    }


def cmd_prepare(args: argparse.Namespace) -> None:
    root = classifier_root()
    data = compute_fp_and_software(root)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    labels = data["labels"]
    paths = data["paths"]
    out_path = results_dir / "workload_a_fp_software_max_probs.csv"
    with out_path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_index",
                "relpath",
                "label_id",
                "fp_argmax",
                "fp_max_prob",
                "software_argmax",
                "software_max_prob",
                "software_sum_prob",
                "matched_pwl_argmax",
                "matched_pwl_max_prob",
                "matched_pwl_sum_prob",
            ]
        )
        for i in range(labels.shape[0]):
            writer.writerow(
                [
                    i,
                    paths[i],
                    int(labels[i]),
                    int(data["fp_argmax"][i]),
                    f"{float(data['fp_max'][i]):.12g}",
                    int(data["software_argmax"][i]),
                    f"{float(data['software_max'][i]):.12g}",
                    f"{float(data['software_sum'][i]):.12g}",
                    int(data["matched_argmax"][i]),
                    f"{float(data['matched_max'][i]):.12g}",
                    f"{float(data['matched_sum'][i]):.12g}",
                ]
            )

    summary = {
        "test_samples": int(labels.shape[0]),
        "classes": len(LABELS_35),
        "logit_shape": list(data["logits"].shape),
        "q16_shape": list(data["logits_q16"].shape),
        "q16_min": int(data["logits_q16"].min()),
        "q16_max": int(data["logits_q16"].max()),
        "q16_saturation_count": int(data["q16_saturation_count"]),
        "coprocessor_input_csv": str(data["input_csv"]),
        "fp_software_csv": str(out_path),
        "tau_0_7_partial": {
            "fp_reference": _fraction_at_tau(data["fp_max"], 0.7),
            "rv32im_software": _fraction_at_tau(data["software_max"], 0.7),
            "rv32im_matched_pwl_recip": _fraction_at_tau(data["matched_max"], 0.7),
        },
    }
    path = results_dir / "workload_a_prepare_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"prepare_done,{path}")


def _fraction_at_tau(values: np.ndarray, tau: float) -> float:
    return float(np.mean(values >= tau))


def load_coprocessor_raw(path: Path) -> Dict[int, dict]:
    rows: Dict[int, dict] = {}
    with path.open("r", encoding="ascii") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["sample_index"])
            rows[idx] = row
    return rows


def build_curves(
    fp_max: np.ndarray,
    software_max: np.ndarray,
    coprocessor_max: np.ndarray,
) -> Dict[str, List[Tuple[float, float]]]:
    return {
        "fp_reference": threshold_curve(fp_max),
        "prometheus_coprocessor": threshold_curve(coprocessor_max),
        "rv32im_software": threshold_curve(software_max),
    }


def build_control_curves(
    fp_max: np.ndarray,
    software_max: np.ndarray,
    matched_max: np.ndarray,
    coprocessor_max: np.ndarray,
) -> Dict[str, List[Tuple[float, float]]]:
    return {
        "fp_reference": threshold_curve(fp_max),
        "prometheus_coprocessor": threshold_curve(coprocessor_max),
        "rv32im_matched_pwl_recip": threshold_curve(matched_max),
        "rv32im_taylor_shift": threshold_curve(software_max),
    }


def write_threshold_csv(path: Path, curves: Dict[str, List[Tuple[float, float]]]) -> None:
    thresholds = [tau for tau, _ in next(iter(curves.values()))]
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(["tau", *curves.keys()])
        for i, tau in enumerate(thresholds):
            writer.writerow([f"{tau:.2f}", *[f"{curves[name][i][1]:.12g}" for name in curves]])


def plot_threshold(path: Path, curves: Dict[str, List[Tuple[float, float]]]) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 2.55), dpi=180)
    styles = {
        "fp_reference": ("FP reference", "o"),
        "prometheus_coprocessor": ("Coprocessor", "s"),
        "rv32im_software": ("RV32I/M software", "^"),
        "rv32im_taylor_shift": ("RV32I/M Taylor+shift", "^"),
        "rv32im_matched_pwl_recip": ("RV32I/M matched PWL", "D"),
    }
    for name, curve in curves.items():
        xs = [tau for tau, _ in curve]
        ys = [frac for _, frac in curve]
        label, marker = styles.get(name, (name, "o"))
        ax.plot(xs, ys, marker=marker, linewidth=1.8, markersize=4.0, label=label)
    ax.set_xlabel("Confidence threshold $\\tau$")
    ax.set_ylabel("Accepted fraction")
    ax.set_xlim(0.49, 0.91)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=True, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def cmd_finalize(args: argparse.Namespace) -> None:
    root = classifier_root()
    results_dir = root / "results"
    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    data = compute_fp_and_software(root)
    raw_path = root / "results" / "workload_a_coprocessor_raw.csv"
    if args.raw_csv:
        raw_path = Path(args.raw_csv).resolve()
    if not raw_path.exists():
        raise SystemExit(f"Coprocessor raw CSV not found: {raw_path}")

    raw = load_coprocessor_raw(raw_path)
    labels = data["labels"]
    paths = data["paths"]
    expected = labels.shape[0]
    missing = [idx for idx in range(expected) if idx not in raw]
    if missing:
        raise SystemExit(f"Coprocessor raw CSV missing {len(missing)} samples; first missing {missing[:5]}")

    cop_argmax = np.empty((expected,), dtype=np.int64)
    cop_max = np.empty((expected,), dtype=np.float64)
    cop_sum = np.empty((expected,), dtype=np.float64)
    cycles = np.empty((expected,), dtype=np.int64)
    for i in range(expected):
        row = raw[i]
        cop_argmax[i] = int(row["coprocessor_argmax"])
        cop_max[i] = float(row["coprocessor_max_prob"])
        cop_sum[i] = float(row["coprocessor_sum_prob"])
        cycles[i] = int(row["cycles"])

    per_sample_path = results_dir / "workload_a_three_path_max_probs.csv"
    with per_sample_path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_index",
                "relpath",
                "label_id",
                "fp_argmax",
                "fp_max_prob",
                "software_argmax",
                "software_max_prob",
                "software_sum_prob",
                "matched_pwl_argmax",
                "matched_pwl_max_prob",
                "matched_pwl_sum_prob",
                "coprocessor_argmax",
                "coprocessor_max_prob",
                "coprocessor_sum_prob",
                "coprocessor_cycles",
            ]
        )
        for i in range(expected):
            writer.writerow(
                [
                    i,
                    paths[i],
                    int(labels[i]),
                    int(data["fp_argmax"][i]),
                    f"{float(data['fp_max'][i]):.12g}",
                    int(data["software_argmax"][i]),
                    f"{float(data['software_max'][i]):.12g}",
                    f"{float(data['software_sum'][i]):.12g}",
                    int(data["matched_argmax"][i]),
                    f"{float(data['matched_max'][i]):.12g}",
                    f"{float(data['matched_sum'][i]):.12g}",
                    int(cop_argmax[i]),
                    f"{float(cop_max[i]):.12g}",
                    f"{float(cop_sum[i]):.12g}",
                    int(cycles[i]),
                ]
            )

    curves = build_curves(data["fp_max"], data["software_max"], cop_max)
    threshold_path = results_dir / "workload_a_threshold_curves_three_path.csv"
    write_threshold_csv(threshold_path, curves)
    plot_path = plots_dir / "workload_a_threshold_curves_three_path.png"
    plot_threshold(plot_path, curves)
    control_curves = build_control_curves(data["fp_max"], data["software_max"], data["matched_max"], cop_max)
    control_threshold_path = results_dir / "workload_a_threshold_curves_matched_control.csv"
    write_threshold_csv(control_threshold_path, control_curves)
    control_plot_path = plots_dir / "workload_a_threshold_curves_matched_control.png"
    plot_threshold(control_plot_path, control_curves)

    tau_07 = {name: next(frac for tau, frac in curve if abs(tau - 0.7) < 1e-9) for name, curve in curves.items()}
    tau_07_control = {
        name: next(frac for tau, frac in curve if abs(tau - 0.7) < 1e-9) for name, curve in control_curves.items()
    }
    summary = {
        "classifier": "Google Speech Commands V2 35-class DS-CNN keyword spotter",
        "test_samples": int(expected),
        "classes": len(LABELS_35),
        "identical_logits_source": str(root / "artifacts" / "workload_a_test_logits.npy"),
        "identical_q16_logits_source": str(root / "artifacts" / "workload_a_test_logits_q16.npy"),
        "coprocessor_raw_csv": str(raw_path),
        "per_sample_max_csv": str(per_sample_path),
        "threshold_curve_csv": str(threshold_path),
        "figure_png": str(plot_path),
        "matched_control_threshold_curve_csv": str(control_threshold_path),
        "matched_control_figure_png": str(control_plot_path),
        "tau_0_7": tau_07,
        "tau_0_7_matched_control": tau_07_control,
        "matched_sum_min": float(data["matched_sum"].min()),
        "matched_sum_mean": float(data["matched_sum"].mean()),
        "matched_sum_max": float(data["matched_sum"].max()),
        "coprocessor_sum_min": float(cop_sum.min()),
        "coprocessor_sum_mean": float(cop_sum.mean()),
        "coprocessor_sum_max": float(cop_sum.max()),
        "coprocessor_cycles_min": int(cycles.min()),
        "coprocessor_cycles_mean": float(cycles.mean()),
        "coprocessor_cycles_max": int(cycles.max()),
    }
    summary_path = results_dir / "workload_a_three_path_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_audit(root, summary)
    print(f"finalize_done,{summary_path}")


def write_audit(root: Path, summary: dict) -> None:
    tau = summary["tau_0_7"]
    tau_control = summary["tau_0_7_matched_control"]
    text = f"""# Workload A Three-Path Audit

Objective: run the same 11,005 Speech Commands V2 test logits through the
floating-point reference, RV32I/M Q16.16 software routine, and Prometheus
coprocessor Softmax paths.

## Input Evidence

- Classifier: {summary['classifier']}.
- Test samples: {summary['test_samples']}.
- Classes / Softmax N: {summary['classes']}.
- FP logits: `artifacts/workload_a_test_logits.npy`.
- Q16.16 logits: `artifacts/workload_a_test_logits_q16.npy`.
- Board input CSV: `cache/workload_a_coprocessor_inputs.csv`.

All three paths use these same pre-Softmax logits. The software and
coprocessor paths use the same Q16.16 quantized logits.

## Output Evidence

- Raw board CSV: `{Path(summary['coprocessor_raw_csv']).relative_to(root)}`.
- Per-sample max-probability CSV: `{Path(summary['per_sample_max_csv']).relative_to(root)}`.
- Threshold curve CSV: `{Path(summary['threshold_curve_csv']).relative_to(root)}`.
- Figure plot: `{Path(summary['figure_png']).relative_to(root)}`.
- Matched-control threshold curve CSV: `{Path(summary['matched_control_threshold_curve_csv']).relative_to(root)}`.
- Matched-control figure plot: `{Path(summary['matched_control_figure_png']).relative_to(root)}`.

## Tau 0.7 Accepted Fractions

- FP reference: {100.0 * tau['fp_reference']:.2f}%.
- Prometheus coprocessor: {100.0 * tau['prometheus_coprocessor']:.2f}%.
- RV32I/M software: {100.0 * tau['rv32im_software']:.2f}%.

## Tau 0.7 Matched-Control Accepted Fractions

- FP reference: {100.0 * tau_control['fp_reference']:.2f}%.
- Prometheus coprocessor: {100.0 * tau_control['prometheus_coprocessor']:.2f}%.
- RV32I/M matched PWL+reciprocal software: {100.0 * tau_control['rv32im_matched_pwl_recip']:.2f}%.
- RV32I/M Taylor+shift software: {100.0 * tau_control['rv32im_taylor_shift']:.2f}%.

## Matched-Control Sanity

- Matched PWL+reciprocal probability-sum range: {summary['matched_sum_min']:.6f} to {summary['matched_sum_max']:.6f}.
- Matched PWL+reciprocal mean probability sum: {summary['matched_sum_mean']:.6f}.

## Coprocessor Sanity

- Probability-sum range: {summary['coprocessor_sum_min']:.6f} to {summary['coprocessor_sum_max']:.6f}.
- Mean probability sum: {summary['coprocessor_sum_mean']:.6f}.
- Cycle range: {summary['coprocessor_cycles_min']} to {summary['coprocessor_cycles_max']}.
- Mean cycles: {summary['coprocessor_cycles_mean']:.2f}.
"""
    (root / "results" / "workload_a_three_path_audit.md").write_text(text, encoding="utf-8")


def cmd_run_board(args: argparse.Namespace) -> None:
    root = classifier_root()
    compute_fp_and_software(root)
    cmd = [str(root / "run_workload_a_coprocessor.sh")]
    if args.max_samples:
        cmd.extend(["--max-samples", str(args.max_samples)])
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Prepare FP/software outputs and coprocessor input CSV.")
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("run-board", help="Run the Prometheus coprocessor path through XSDB.")
    p.add_argument("--max-samples", type=int, default=None, help="Optional smoke-test prefix length.")
    p.set_defaults(func=cmd_run_board)
    p = sub.add_parser("finalize", help="Merge board output, generate curves, and write audit data.")
    p.add_argument("--raw-csv", default=None, help="Optional raw coprocessor CSV override.")
    p.set_defaults(func=cmd_finalize)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
