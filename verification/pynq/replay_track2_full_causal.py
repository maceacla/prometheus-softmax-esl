#!/usr/bin/env python3
"""Replay prepared DistilGPT2 full-causal rows through PYNQ Linux."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def release_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_row_lengths(text: str, maximum: int) -> list[int]:
    if not text or text == "all":
        return list(range(1, maximum + 1))
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    bad = [n for n in out if n < 1 or n > maximum]
    if bad:
        raise ValueError(f"Row lengths outside 1..{maximum}: {bad}")
    return sorted(dict.fromkeys(out))


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="ascii", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def resolve_repo_path(root: Path, text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else root / path


def parse_args() -> argparse.Namespace:
    root = release_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="track2_distilgpt2_wikitext_n128_s1000")
    parser.add_argument("--row-lengths", default="all", help="Examples: all, 1-128, 1,2,4,8,16,32,64,128")
    parser.add_argument("--bit", type=Path, default=root / "bitstream" / "pynq_z1" / "prometheus_pynq_z1.bit")
    parser.add_argument("--program-dir", type=Path, default=root / "verification" / "pynq" / "programs")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-rows", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = release_root()
    results_dir = root / "workloads" / "attention" / "extensions" / args.run_id / "results"
    prepare_path = results_dir / "track2_full_causal_prepare_summary.json"
    if not prepare_path.exists():
        raise SystemExit(f"Missing prepare summary: {prepare_path}")

    prepare = json.loads(prepare_path.read_text(encoding="utf-8"))
    sequence_length = int(prepare["sequence_length_n"])
    row_lengths = parse_row_lengths(args.row_lengths, sequence_length)
    board_runs_path = results_dir / "track2_full_causal_board_runs.json"
    if board_runs_path.exists() and args.resume:
        board_runs = json.loads(board_runs_path.read_text(encoding="utf-8")).get("per_n", {})
    else:
        board_runs = {}

    replay_script = root / "verification" / "pynq" / "replay_softmax_csv.py"
    fpga_programmed = False
    for n in row_lengths:
        entry = prepare["per_n"][str(n)]
        expected_rows = int(entry["rows"])
        input_csv = resolve_repo_path(root, entry["input_csv"])
        output_csv = results_dir / f"track2_full_causal_n{n:03d}_coprocessor_probs.csv"
        log_path = results_dir / f"track2_full_causal_n{n:03d}_pynq.log"
        program = args.program_dir / f"softmax_accel_soc_n{n}.txt"

        if args.resume and output_csv.exists():
            observed = count_csv_rows(output_csv)
            if args.max_rows:
                expected_for_run = min(expected_rows, args.max_rows)
            else:
                expected_for_run = expected_rows
            if observed == expected_for_run:
                board_runs[str(n)] = {
                    "row_length_n": n,
                    "output_csv": str(output_csv.relative_to(root)),
                    "log": str(log_path.relative_to(root)),
                    "elapsed_seconds": board_runs.get(str(n), {}).get("elapsed_seconds"),
                    "skipped_existing": True,
                }
                print(f"pynq_full_causal_skip_n,{n},{observed},{output_csv}", flush=True)
                continue

        cmd = [
            sys.executable,
            str(replay_script),
            "--bit",
            str(args.bit),
            "--program",
            str(program),
            "--input-csv",
            str(input_csv),
            "--output-csv",
            str(output_csv),
            "--n",
            str(n),
            "--timeout",
            str(args.timeout),
        ]
        if fpga_programmed:
            cmd.append("--no-program-fpga")
        if args.max_rows:
            cmd.extend(["--max-rows", str(args.max_rows)])

        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("cmd," + " ".join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        elapsed = time.time() - t0
        board_runs[str(n)] = {
            "row_length_n": n,
            "output_csv": str(output_csv.relative_to(root)),
            "log": str(log_path.relative_to(root)),
            "elapsed_seconds": elapsed,
            "skipped_existing": False,
        }
        fpga_programmed = True
        board_runs_path.write_text(json.dumps({"run_id": args.run_id, "per_n": board_runs}, indent=2) + "\n", encoding="utf-8")
        print(f"pynq_full_causal_done_n,{n},{expected_rows},{elapsed:.3f},{output_csv}", flush=True)

    board_runs_path.write_text(json.dumps({"run_id": args.run_id, "per_n": board_runs}, indent=2) + "\n", encoding="utf-8")
    print(f"pynq_full_causal_done,{board_runs_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
