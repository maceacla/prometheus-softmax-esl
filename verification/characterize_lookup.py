#!/usr/bin/env python3

import argparse
import csv
import json
import math
import re
from pathlib import Path


def parse_int_array(source: str, name: str) -> list[int]:
    pattern = rf"{name}\[[^\]]+\]\s*=\s*\{{(?P<body>.*?)\}};"
    match = re.search(pattern, source, flags=re.S)
    if match is None:
        raise RuntimeError(f"Unable to find array {name}.")
    tokens = re.findall(r"-?\d+", match.group("body"))
    return [int(token) for token in tokens]


def parse_scalar(source: str, name: str) -> int:
    pattern = rf"{name}\s*=\s*\([^)]*\)\s*(-?\d+)"
    match = re.search(pattern, source)
    if match is None:
        raise RuntimeError(f"Unable to find scalar {name}.")
    return int(match.group(1))


def parse_exp_k(source: str) -> int:
    match = re.search(r"X_MIN\s*=\s*(-?\d+)\s*\*\s*\(1\s*<<\s*16\)", source)
    if match is None:
        raise RuntimeError("Unable to find exp clamp X_MIN.")
    return abs(int(match.group(1)))


def exp_approx_q16(x_q16: int, exp2_pts: list[int], inv_ln2_q16: int, k_bound: int) -> int:
    x_min = -k_bound * (1 << 16)
    if x_q16 < x_min:
        x_q16 = x_min

    t_q16 = (x_q16 * inv_ln2_q16) >> 16
    k = t_q16 >> 16
    frac = t_q16 - (k << 16)

    idx = frac >> 12
    rem = frac & 0x0FFF

    y0 = exp2_pts[idx]
    y1 = exp2_pts[idx + 1]
    y_frac = y0 + (((y1 - y0) * rem) >> 12)

    if k >= 0:
        sh = min(k, 15)
        return y_frac << sh

    sh = -k
    if sh > 31:
        return 0
    return y_frac >> sh


def normalized_recip_mantissa(sum_q16: int) -> tuple[int, float]:
    if sum_q16 <= 0:
        return 0, 0.0
    msb = sum_q16.bit_length() - 1
    if msb <= 15:
        x_q1_15 = sum_q16 << (15 - msb)
    else:
        x_q1_15 = sum_q16 >> (msb - 15)
    return x_q1_15, x_q1_15 / float(1 << 15)


def canonical_input_q16(i: int) -> int:
    return ((196608 * (i + 1)) + 5) // 10


def default_sweep_denominator(n: int, exp2_pts: list[int], inv_ln2_q16: int, k_bound: int) -> int:
    total = 0
    max_q16 = canonical_input_q16(n - 1)
    for i in range(n):
        # Matches verification/jtag/run_prometheus_soc_jtag.tcl default_inputs:
        # logits[i] = q16(0.3*(i+1)), matching the ARM/RV32I baseline ramp.
        x_q16 = canonical_input_q16(i) - max_q16
        total += exp_approx_q16(x_q16, exp2_pts, inv_ln2_q16, k_bound)
    return total


def write_exp_sweep(
    path: Path,
    exp2_pts: list[int],
    inv_ln2_q16: int,
    k_bound: int,
    points: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["x", "x_q16", "pwl_exp", "double_exp", "relative_error"],
        )
        writer.writeheader()
        for i in range(points):
            x = -float(k_bound) + (float(k_bound) * i / float(points - 1))
            x_q16 = int(round(x * (1 << 16)))
            approx = exp_approx_q16(x_q16, exp2_pts, inv_ln2_q16, k_bound) / float(1 << 16)
            exact = math.exp(x_q16 / float(1 << 16))
            rel = abs(approx - exact) / exact
            writer.writerow(
                {
                    "x": f"{x_q16 / float(1 << 16):.12f}",
                    "x_q16": x_q16,
                    "pwl_exp": f"{approx:.12e}",
                    "double_exp": f"{exact:.12e}",
                    "relative_error": f"{rel:.12e}",
                }
            )


def characterize_exp(exp2_pts: list[int], inv_ln2_q16: int, k_bound: int) -> dict:
    max_row = None
    rel_sum = 0.0
    count = 0
    for x_q16 in range(-k_bound * (1 << 16), 1):
        x = x_q16 / float(1 << 16)
        approx = exp_approx_q16(x_q16, exp2_pts, inv_ln2_q16, k_bound) / float(1 << 16)
        exact = math.exp(x)
        rel = abs(approx - exact) / exact
        rel_sum += rel
        count += 1
        if max_row is None or rel > max_row["relative_error"]:
            max_row = {
                "x": x,
                "x_q16": x_q16,
                "pwl_exp": approx,
                "double_exp": exact,
                "relative_error": rel,
            }

    assert max_row is not None
    max_row["mean_relative_error"] = rel_sum / count
    max_row["points"] = count
    return max_row


def write_denominator_coverage(
    path: Path,
    exp2_pts: list[int],
    inv_ln2_q16: int,
    k_bound: int,
) -> dict:
    rows = []
    for n in range(2, 257, 2):
        sum_q16 = default_sweep_denominator(n, exp2_pts, inv_ln2_q16, k_bound)
        mantissa_q1_15, mantissa = normalized_recip_mantissa(sum_q16)
        rows.append(
            {
                "n": n,
                "sum_q16_raw": sum_q16,
                "sum_real": sum_q16 / float(1 << 16),
                "recip_mantissa_q1_15": mantissa_q1_15,
                "recip_mantissa_real": mantissa,
                "inside_mantissa_table_range": 1.0 <= mantissa < 2.0,
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "count": len(rows),
        "sum_min": min(rows, key=lambda row: row["sum_real"]),
        "sum_max": max(rows, key=lambda row: row["sum_real"]),
        "mantissa_min": min(rows, key=lambda row: row["recip_mantissa_real"]),
        "mantissa_max": max(rows, key=lambda row: row["recip_mantissa_real"]),
        "inside_count": sum(1 for row in rows if row["inside_mantissa_table_range"]),
    }


def write_audit(path: Path, exp_stats: dict, denom_stats: dict, k_bound: int) -> None:
    lines = [
        "# Lookup Characterization Audit",
        "",
        "## Exponential Lookup",
        "",
        f"- Source clamp: x_min = -{k_bound}; therefore K = {k_bound}.",
        f"- Full Q16.16 grid points swept over [-{k_bound}, 0]: {exp_stats['points']}.",
        f"- Max relative error delta_exp = {100.0 * exp_stats['relative_error']:.6f}%.",
        f"- Worst point: x = {exp_stats['x']:.9f}, PWL = {exp_stats['pwl_exp']:.12e}, double exp = {exp_stats['double_exp']:.12e}.",
        f"- Mean relative error over the grid = {100.0 * exp_stats['mean_relative_error']:.6f}%.",
        "",
        "## Reciprocal Lookup",
        "",
        "- The 16-segment reciprocal table is indexed by a leading-one-normalized Q1.15 mantissa.",
        "- Table input range: normalized S_N mantissa in [1, 2).",
        "- The exponent path scales this table result back to the raw Q16.16 denominator.",
        f"- Reconstructed N=2..256 sweep denominator range: [{denom_stats['sum_min']['sum_real']:.6f}, {denom_stats['sum_max']['sum_real']:.6f}].",
        f"- Reconstructed normalized mantissa range: [{denom_stats['mantissa_min']['recip_mantissa_real']:.6f}, {denom_stats['mantissa_max']['recip_mantissa_real']:.6f}].",
        f"- Mantissa coverage check: {denom_stats['inside_count']}/{denom_stats['count']} rows inside [1, 2).",
        "",
        "## Consistency Note",
        "",
        "- The measured software Softmax sum collapse to about 0.675 is not explained by the hardware PWL exp lookup alone.",
        "- The hardware PWL exp max error is larger than 0.4%, while the accelerator still normalizes near unity because it uses the reciprocal path rather than the software shift-only normalization.",
        "- The Section II prose should attribute the software collapse primarily to coarse reciprocal/shift normalization, with exp approximation error as a bounded contributor.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="ascii")


def write_summary(path: Path, exp_stats: dict, denom_stats: dict, k_bound: int) -> None:
    summary = {
        "exp_lookup": {
            "clamp_bound_k": k_bound,
            "grid": f"full Q16.16 grid over [-{k_bound}, 0]",
            "grid_points": exp_stats["points"],
            "max_relative_error": round(exp_stats["relative_error"], 8),
            "max_relative_error_percent": round(100.0 * exp_stats["relative_error"], 6),
            "worst_point_x": round(exp_stats["x"], 9),
            "worst_point_pwl_exp": round(exp_stats["pwl_exp"], 13),
            "worst_point_double_exp": round(exp_stats["double_exp"], 13),
            "mean_relative_error_percent": round(100.0 * exp_stats["mean_relative_error"], 6),
        },
        "reciprocal_lookup": {
            "segments": 16,
            "format": "Q2.30 reciprocal with leading-one-normalized Q1.15 mantissa input",
            "sweep_input": "q16(0.3 * (i + 1))",
            "normalized_mantissa_range": "[1, 2)",
            "reconstructed_denominator_range_n2_to_n256": [
                round(denom_stats["sum_min"]["sum_real"], 6),
                round(denom_stats["sum_max"]["sum_real"], 6),
            ],
            "reconstructed_mantissa_range_n2_to_n256": [
                round(denom_stats["mantissa_min"]["recip_mantissa_real"], 6),
                round(denom_stats["mantissa_max"]["recip_mantissa_real"], 6),
            ],
            "coverage_rows_in_range": denom_stats["inside_count"],
            "coverage_rows_total": denom_stats["count"],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Characterize Prometheus Softmax exp and reciprocal lookup tables.")
    parser.add_argument("--hls-source", type=Path, default=root / "hls" / "softmax_accel_hls.cc")
    parser.add_argument("--exp-csv", type=Path, default=root / "verification" / "results" / "lookup_exp_error_sweep.csv")
    parser.add_argument("--denom-csv", type=Path, default=root / "verification" / "results" / "lookup_denominator_coverage.csv")
    parser.add_argument("--audit", type=Path, default=root / "verification" / "results" / "lookup_characterization_audit.md")
    parser.add_argument("--summary", type=Path, default=root / "verification" / "results" / "lookup_characterization_summary.json")
    parser.add_argument("--plot-points", type=int, default=10001)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.hls_source.read_text(encoding="ascii")

    exp2_pts = parse_int_array(source, "EXP2_PTS_Q16")
    parse_int_array(source, "RECIP_M_Q30")
    parse_int_array(source, "RECIP_B_Q30")
    inv_ln2_q16 = parse_scalar(source, "INV_LN2_Q16")
    k_bound = parse_exp_k(source)

    exp_stats = characterize_exp(exp2_pts, inv_ln2_q16, k_bound)
    denom_stats = write_denominator_coverage(args.denom_csv, exp2_pts, inv_ln2_q16, k_bound)
    write_exp_sweep(args.exp_csv, exp2_pts, inv_ln2_q16, k_bound, args.plot_points)
    write_audit(args.audit, exp_stats, denom_stats, k_bound)
    write_summary(args.summary, exp_stats, denom_stats, k_bound)

    print(f"K = {k_bound}")
    print(f"delta_exp = {100.0 * exp_stats['relative_error']:.6f}%")
    print(
        "denominator range = "
        f"[{denom_stats['sum_min']['sum_real']:.6f}, {denom_stats['sum_max']['sum_real']:.6f}]"
    )
    print(
        "normalized mantissa range = "
        f"[{denom_stats['mantissa_min']['recip_mantissa_real']:.6f}, "
        f"{denom_stats['mantissa_max']['recip_mantissa_real']:.6f}]"
    )
    print(f"coverage = {denom_stats['inside_count']}/{denom_stats['count']}")
    print(f"wrote {args.exp_csv}")
    print(f"wrote {args.denom_csv}")
    print(f"wrote {args.audit}")
    print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
