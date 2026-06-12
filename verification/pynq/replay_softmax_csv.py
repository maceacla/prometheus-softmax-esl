#!/usr/bin/env python3
"""Replay Softmax input CSV rows through the PYNQ-Linux PL path.

Input CSV format matches the existing XSDB workload replay scripts:
row_index,label_id,logit_q16_0,...,logit_q16_N-1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from run_six_point_regression import (
    CLOCK_HZ,
    DBG_BASE,
    INPUT_BASE,
    PROB_BASE,
    PrometheusPynq,
    q16_to_float,
    to_s32,
    to_u32,
    words_from_hex,
)


def parse_i32(text: str) -> int:
    text = text.strip()
    if text.lower().startswith("0x"):
        value = int(text, 16)
    else:
        value = int(text, 10)
    return to_s32(value)


def run_row(soc: PrometheusPynq, row: list[str], n: int, timeout_s: float, id_field: str) -> dict:
    if len(row) != n + 2:
        raise ValueError(f"Expected {n + 2} CSV fields, got {len(row)}")
    row_index = row[0]
    label_id = row[1]
    logits = [parse_i32(value) for value in row[2:]]

    soc.zero_words(PROB_BASE, n)
    soc.zero_words(DBG_BASE, 4)
    soc.write_words(INPUT_BASE, [to_u32(value) for value in logits])
    soc.pulse_start()
    status = soc.wait_done(timeout_s)

    probs = [to_s32(soc.read_word(PROB_BASE + 4 * i)) for i in range(n)]
    sum_q16 = sum(probs)
    cycles = (status >> 4) & 0x0FFFFFFF
    argmax = max(range(n), key=lambda i: probs[i])
    out = {
        id_field: row_index,
        "label_id": label_id,
        "coprocessor_argmax": argmax,
        "coprocessor_max_prob": probs[argmax] / 65536.0,
        "coprocessor_sum_q16": sum_q16,
        "coprocessor_sum_prob": sum_q16 / 65536.0,
        "cycles": cycles,
        "latency_us": cycles * 1_000_000.0 / CLOCK_HZ,
        "debug_max_x_q16": to_s32(soc.read_word(DBG_BASE + 0x0)),
        "debug_sum_q16": to_s32(soc.read_word(DBG_BASE + 0x4)),
        "debug_shift": to_s32(soc.read_word(DBG_BASE + 0x8)),
        "debug_max_x": q16_to_float(soc.read_word(DBG_BASE + 0x0)),
        "debug_sum": q16_to_float(soc.read_word(DBG_BASE + 0x4)),
    }
    for i, prob in enumerate(probs):
        out[f"prob_q16_{i}"] = prob
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bit", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--no-program-fpga", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    soc = PrometheusPynq(args.bit, download=not args.no_program_fpga)
    soc.write_words(0x0, words_from_hex(args.program))

    id_field = "row_index"
    with args.input_csv.open("r", newline="", encoding="ascii") as src:
        reader = csv.reader(src)
        for row in reader:
            if row:
                if row[0] in ("row_index", "sample_index"):
                    id_field = row[0]
                break

    output_fields = [id_field, "label_id", "coprocessor_argmax", "coprocessor_max_prob"]
    output_fields += [f"prob_q16_{i}" for i in range(args.n)]
    output_fields += [
        "coprocessor_sum_q16",
        "coprocessor_sum_prob",
        "cycles",
        "latency_us",
        "debug_max_x_q16",
        "debug_sum_q16",
        "debug_shift",
        "debug_max_x",
        "debug_sum",
    ]

    count = 0
    with args.input_csv.open("r", newline="", encoding="ascii") as src, args.output_csv.open(
        "w", newline="", encoding="ascii"
    ) as dst:
        reader = csv.reader(src)
        writer = csv.DictWriter(dst, fieldnames=output_fields)
        writer.writeheader()
        for row in reader:
            if not row:
                continue
            if row[0] == "row_index" or row[0] == "sample_index":
                continue
            writer.writerow(run_row(soc, row, args.n, args.timeout, id_field))
            count += 1
            if count % 1000 == 0:
                print(f"processed {count} rows")
            if args.max_rows and count >= args.max_rows:
                break
    print(f"wrote {count} rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
