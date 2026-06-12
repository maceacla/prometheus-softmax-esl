#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def extract_json_block(text: str) -> dict:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            result, _ = decoder.raw_decode(text[idx:])
            return result
        except json.JSONDecodeError:
            continue
    raise RuntimeError("Unable to locate JSON result in XSDB output.")


def load_coprocessor_rows(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with path.open("r", newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            n = int(row["n"])
            rows[n] = row
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "n",
        "iterations",
        "arm_cycles_total",
        "arm_cycles_avg",
        "arm_latency_us",
        "arm_sum",
        "arm_sum_error",
        "arm_shift",
        "arm_exp_sum",
        "arm_checksum",
        "arm_p_first_q16",
        "arm_p_mid_q16",
        "arm_p_last_q16",
        "input_first_q16",
        "input_last_q16",
        "coprocessor_cycles",
        "coprocessor_latency_us",
        "coprocessor_sum",
        "coprocessor_over_arm_speedup",
        "coprocessor_latency_div_arm_latency",
    ]
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def routine_name(routine_id: int) -> str:
    names = {
        0x54534846: "Q16.16 Taylor7 exponential plus shift normalization",
        0x50575243: "Q16.16 matched 17-point PWL exponential plus 16-segment Q2.30 reciprocal",
    }
    return names.get(routine_id, f"unknown routine id 0x{routine_id:08X}")


def sctlr_note(metadata: dict) -> str:
    sctlr = int(metadata.get("sctlr", 0))
    return (
        f"SCTLR=0x{sctlr:08X} "
        f"(MMU={'on' if metadata.get('sctlr_mmu') else 'off'}, "
        f"D-cache={'on' if metadata.get('sctlr_dcache') else 'off'}, "
        f"I-cache={'on' if metadata.get('sctlr_icache') else 'off'}, "
        f"branch prediction={'on' if metadata.get('sctlr_branch_prediction') else 'off'})."
    )


def compare_rv_baseline_sums(path: Path, csv_rows: list[dict], routine_id: int) -> str:
    if routine_id == 0x50575243 and "matched" not in path.name:
        return (
            "RV32I/M matched full-sweep comparison not run here; the default RV32I/M "
            "baseline CSV is the Taylor7+shift routine and is intentionally not "
            "algorithm-comparable to this matched PWL+reciprocal ARM run."
        )
    if not path.exists():
        return f"RV32I/M baseline CSV not found: `{path}`."

    rv_rows: dict[int, dict] = {}
    with path.open("r", newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rv_rows[int(row["n"])] = row

    compared = 0
    mismatches: list[int] = []
    for row in csv_rows:
        n = int(row["n"])
        rv_row = rv_rows.get(n)
        if rv_row is None:
            continue
        compared += 1
        if abs(float(row["arm_sum"]) - float(rv_row["sum"])) > 1e-9:
            mismatches.append(n)

    if mismatches:
        return (
            f"RV32I/M software baseline comparison: {len(mismatches)} sum mismatches "
            f"across {compared} compared rows; first mismatches: {mismatches[:8]}."
        )
    return f"RV32I/M software baseline comparison: output sums match for {compared}/{len(csv_rows)} rows."


def write_audit(
    path: Path,
    result: dict,
    csv_rows: list[dict],
    coprocessor_csv: Path,
    csv_path: Path,
    raw_log: Path,
    rv_baseline_csv: Path,
) -> None:
    metadata = result["metadata"]
    by_n = {int(row["n"]): row for row in csv_rows}
    expected_rows = ((int(metadata["n_end"]) - int(metadata["n_start"])) // int(metadata["n_step"])) + 1
    rv_baseline_note = compare_rv_baseline_sums(rv_baseline_csv, csv_rows, int(metadata["routine_id"]))
    lines = [
        "# ARM Cortex-A9 Softmax Baseline Audit",
        "",
        "## Method",
        "",
        "- Target: Zynq-7020 PS, ARM Cortex-A9 #0.",
        "- Execution path: bare-metal ELF loaded over XSDB/JTAG.",
        "- Memory placement: benchmark ELF and result block in Zynq OCM.",
        "- PYNQ Linux is not used by this run; Linux CSVs can be used as external comparison data.",
        "- Timer: ARM PMU cycle counter (`PMCCNTR`).",
        f"- CPU frequency used for conversion: {metadata['cpu_hz']} Hz.",
        f"- Iterations per N: {metadata['iterations']}.",
        f"- Software routine: {routine_name(int(metadata['routine_id']))}.",
        f"- CPU state: {sctlr_note(metadata)}",
        "- No `libm` exponential is used.",
        "- Default input mode: RV32I software baseline logits, `q16(0.3 * (i + 1))`.",
        "",
        "## Artifacts",
        "",
        f"- Raw XSDB log: `{raw_log.name}`",
        f"- Merged CSV: `{csv_path.name}`",
        f"- Coprocessor comparison CSV: `{coprocessor_csv}`",
        f"- RV32I/M baseline CSV: `{rv_baseline_csv}`",
        "",
        "## Key Results",
        "",
    ]

    for n in (128, 256):
        row = by_n.get(n)
        if row is None:
            lines.append(f"- N={n}: missing.")
            continue
        lines.append(
            f"- N={n}: ARM {float(row['arm_latency_us']):.6f} us, "
            f"coprocessor {float(row['coprocessor_latency_us']):.6f} us, "
            f"coprocessor-over-ARM speedup {float(row['coprocessor_over_arm_speedup']):.3f}x."
        )

    lines.extend(
        [
            "",
            "## Correctness Checks",
            "",
            f"- Row coverage: {len(csv_rows)}/{expected_rows} rows for N={metadata['n_start']}..{metadata['n_end']} step {metadata['n_step']}.",
            f"- {rv_baseline_note}",
            "",
            "## Notes",
            "",
            "The external baseline is still the real ARM Cortex-A9 processor on the PYNQ-Z1.",
            "This JTAG path is retained for diagnostics and controlled cache-state comparisons.",
            "For the paper ARM timing baseline, prefer the PYNQ Linux userspace benchmark.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="ascii")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    release_root = script_dir.parent.parent
    default_coprocessor = release_root / "verification" / "results" / "prometheus_soc_n_sweep.csv"
    if not default_coprocessor.exists():
        default_coprocessor = release_root / "verification" / "results" / "prometheus_soc_n_sweep_regression.csv"
    default_rv_baseline = (
        release_root.parent.parent / "ELEC5803" / "extendo" / "jtag" / "results" / "baseline_cpu_n_sweep.csv"
    )

    parser = argparse.ArgumentParser(
        description="Run the bare-metal ARM Cortex-A9 Q16.16 Softmax baseline over JTAG."
    )
    parser.add_argument("--build", action="store_true", help="Build the ARM ELF before running.")
    parser.add_argument(
        "--from-raw-log",
        action="store_true",
        help="Parse the existing raw XSDB log instead of running XSDB again.",
    )
    parser.add_argument(
        "--build-script",
        type=Path,
        default=script_dir / "build_arm_softmax_bench.sh",
        help="Build script path.",
    )
    parser.add_argument(
        "--runner",
        type=Path,
        default=script_dir / "run_arm_softmax_bench_xsdb.sh",
        help="XSDB runner wrapper.",
    )
    parser.add_argument(
        "--elf",
        type=Path,
        default=script_dir / "build" / "arm_softmax_bench.elf",
        help="ARM benchmark ELF.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=20000,
        help="XSDB poll timeout in milliseconds.",
    )
    parser.add_argument(
        "--result-base",
        type=lambda value: int(value, 0),
        default=0x00020000,
        help="ARM result block base address passed to XSDB.",
    )
    parser.add_argument(
        "--run-ps-init",
        action="store_true",
        help="Run ps7_init/ps7_post_config in XSDB before downloading the ARM ELF.",
    )
    parser.add_argument(
        "--skip-system-reset",
        action="store_true",
        help="Do not issue rst -system in XSDB before running the ARM ELF.",
    )
    parser.add_argument(
        "--stop-before-readback",
        action="store_true",
        help="Wait a fixed interval, stop the CPU, then read the ARM result block.",
    )
    parser.add_argument(
        "--post-run-wait-ms",
        type=int,
        default=15000,
        help="Wait interval used with --stop-before-readback.",
    )
    parser.add_argument(
        "--coprocessor-csv",
        type=Path,
        default=default_coprocessor,
        help="Prometheus coprocessor sweep CSV.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=release_root / "verification" / "results" / "arm_cortex_a9_softmax_baseline.csv",
        help="Output merged CSV path.",
    )
    parser.add_argument(
        "--raw-log",
        type=Path,
        default=release_root / "verification" / "results" / "arm_cortex_a9_softmax_baseline_xsdb.log",
        help="Raw XSDB log output path.",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=release_root / "verification" / "results" / "arm_cortex_a9_softmax_baseline_audit.md",
        help="Audit note output path.",
    )
    parser.add_argument(
        "--rv-baseline-csv",
        type=Path,
        default=default_rv_baseline,
        help="RV32I/M software baseline CSV used for output-sum cross-check.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.build:
        subprocess.run([str(args.build_script)], check=True)

    if not args.from_raw_log and not args.elf.exists():
        raise SystemExit(f"ELF not found: {args.elf}. Run with --build first.")
    if not args.coprocessor_csv.exists():
        raise SystemExit(f"Coprocessor CSV not found: {args.coprocessor_csv}")

    if args.from_raw_log:
        if not args.raw_log.exists():
            raise SystemExit(f"Raw log not found: {args.raw_log}")
        combined = args.raw_log.read_text(encoding="ascii")
    else:
        cmd = [
            str(args.runner),
            "--elf",
            str(args.elf),
            "--timeout-ms",
            str(args.timeout_ms),
            "--result-base",
            f"0x{args.result_base:08X}",
        ]
        if args.run_ps_init:
            cmd.append("--run-ps-init")
        if args.skip_system_reset:
            cmd.append("--skip-system-reset")
        if args.stop_before_readback:
            cmd.append("--stop-before-readback")
            cmd.extend(["--post-run-wait-ms", str(args.post_run_wait_ms)])
        completed = subprocess.run(cmd, capture_output=True, text=True)
        combined = "\n".join(part for part in [completed.stdout, completed.stderr] if part)
        args.raw_log.parent.mkdir(parents=True, exist_ok=True)
        args.raw_log.write_text(combined, encoding="ascii")
        if completed.returncode != 0:
            raise RuntimeError(f"XSDB runner failed with exit code {completed.returncode}. See {args.raw_log}")

    result = extract_json_block(combined)
    metadata = result["metadata"]
    cpu_hz = float(metadata["cpu_hz"])
    coprocessor_rows = load_coprocessor_rows(args.coprocessor_csv)

    rows: list[dict] = []
    for row in result["rows"]:
        n = int(row["n"])
        iterations = int(row["iterations"])
        cycles_total = int(row["cycles_total"])
        cycles_avg = cycles_total / iterations
        arm_latency_us = cycles_avg * 1_000_000.0 / cpu_hz
        arm_sum = float(row["prob_sum"])
        cop = coprocessor_rows.get(n)
        if cop is None:
            raise RuntimeError(f"Missing coprocessor row for N={n} in {args.coprocessor_csv}")
        cop_latency_us = float(cop["latency_us"])
        speedup = arm_latency_us / cop_latency_us if cop_latency_us else 0.0
        inverse = cop_latency_us / arm_latency_us if arm_latency_us else 0.0
        rows.append(
            {
                "n": n,
                "iterations": iterations,
                "arm_cycles_total": cycles_total,
                "arm_cycles_avg": f"{cycles_avg:.6f}",
                "arm_latency_us": f"{arm_latency_us:.9f}",
                "arm_sum": f"{arm_sum:.9f}",
                "arm_sum_error": f"{abs(arm_sum - 1.0):.9f}",
                "arm_shift": int(row["shift"]),
                "arm_exp_sum": f"{float(row['exp_sum']):.9f}",
                "arm_checksum": int(row["checksum"]),
                "arm_p_first_q16": int(row["p_first_q16"]),
                "arm_p_mid_q16": int(row["p_mid_q16"]),
                "arm_p_last_q16": int(row["p_last_q16"]),
                "input_first_q16": int(row["input_first_q16"]),
                "input_last_q16": int(row["input_last_q16"]),
                "coprocessor_cycles": int(cop["cycles"]),
                "coprocessor_latency_us": f"{cop_latency_us:.9f}",
                "coprocessor_sum": f"{float(cop['sum']):.9f}",
                "coprocessor_over_arm_speedup": f"{speedup:.9f}",
                "coprocessor_latency_div_arm_latency": f"{inverse:.9f}",
            }
        )

    write_csv(args.csv, rows)
    write_audit(args.audit, result, rows, args.coprocessor_csv, args.csv, args.raw_log, args.rv_baseline_csv)

    by_n = {row["n"]: row for row in rows}
    print(f"Wrote {len(rows)} rows to {args.csv}")
    for n in (128, 256):
        row = by_n.get(n)
        if row:
            print(
                f"N={n}: ARM {float(row['arm_latency_us']):.6f} us, "
                f"coprocessor {float(row['coprocessor_latency_us']):.6f} us, "
                f"speedup {float(row['coprocessor_over_arm_speedup']):.3f}x"
            )
    print(f"Audit: {args.audit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
