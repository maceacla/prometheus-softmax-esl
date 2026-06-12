#!/usr/bin/env python3

import argparse
import csv
import json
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
    raise RuntimeError("Unable to locate JSON result in XSDB log.")


def u32(value: int) -> int:
    return value & 0xFFFFFFFF


def s32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def add_wrap_i32(a: int, b: int) -> int:
    return s32(u32(a) + u32(b))


def qmul_q16_round(a: int, b: int) -> int:
    product = int(a) * int(b)
    product += 1 << 15
    return s32(product >> 16)


def exp_taylor7_q16(x: int) -> int:
    x2 = qmul_q16_round(x, x)
    x3 = qmul_q16_round(x2, x)
    x4 = qmul_q16_round(x3, x)
    x5 = qmul_q16_round(x4, x)
    x6 = qmul_q16_round(x5, x)
    x7 = qmul_q16_round(x6, x)

    y = 0
    for term in (
        1 << 16,
        x,
        qmul_q16_round(x2, 32768),
        qmul_q16_round(x3, 10923),
        qmul_q16_round(x4, 2731),
        qmul_q16_round(x5, 546),
        qmul_q16_round(x6, 91),
        qmul_q16_round(x7, 13),
    ):
        y = add_wrap_i32(y, term)
    return 0 if y < 0 else y


def input_value_q16(i: int) -> int:
    return ((196608 * (i + 1)) + 5) // 10


EXP2_PTS_Q16 = [
    65536, 68450, 71495, 74716, 78085, 81633, 85355, 89284, 93423,
    97786, 102391, 107255, 112401, 117854, 123642, 129794, 136350,
]
INV_LN2_Q16 = 94548
RECIP_M_Q30 = [
    -1010580540, -898293814, -803736570, -722936151,
    -653277082, -592834072, -540096489, -493846624,
    -453083640, -416972960, -384811362, -356001297,
    -330030611, -306457464, -284899613, -277094664,
]
RECIP_B_Q30 = [
    2084322364, 1965017717, 1858640818, 1763238700,
    1677175463, 1599074407, 1527760126, 1462211896,
    1401533158, 1344924449, 1291668851, 1241119251,
    1192687225, 1145832795, 1100053996, 1091060241,
]


def exp_pwl_q16(x_q16: int) -> int:
    x_min = -(8 << 16)
    if x_q16 < x_min:
        x_q16 = x_min
    t_q16 = (int(x_q16) * INV_LN2_Q16) >> 16
    k = t_q16 >> 16
    frac = t_q16 - (k << 16)
    idx = (frac >> 12) & 0xF
    rem = frac & 0x0FFF
    y0 = EXP2_PTS_Q16[idx]
    y1 = EXP2_PTS_Q16[idx + 1]
    y_frac = y0 + (((y1 - y0) * rem) >> 12)
    if k >= 0:
        return u32(y_frac << min(k, 15))
    shift = -k
    if shift > 31:
        return 0
    return u32(y_frac >> shift)


def recip_sum_q2_30(sum_q16: int) -> int:
    sum_q16 = u32(sum_q16)
    if sum_q16 == 0:
        return 0x7FFFFFFF
    msb = sum_q16.bit_length() - 1
    if msb <= 15:
        x_q1_15 = (sum_q16 << (15 - msb)) & 0xFFFF
    else:
        x_q1_15 = (sum_q16 >> (msb - 15)) & 0xFFFF
    seg = (x_q1_15 - 0x8000) >> 11
    seg = min(max(seg, 0), 15)
    inv_x_q30 = ((RECIP_M_Q30[seg] * x_q1_15) >> 15) + RECIP_B_Q30[seg]
    e = msb - 16
    inv_sum = inv_x_q30 >> e if e >= 0 else inv_x_q30 << (-e)
    inv_sum = min(max(inv_sum, 0), 0x7FFFFFFF)
    return u32(inv_sum)


def reference_probs_taylor_shift_q16(n: int) -> tuple[list[int], int]:
    inputs = [input_value_q16(i) for i in range(n)]
    max_x = max(inputs)
    x_min = -(8 << 16)

    probs: list[int] = []
    exp_sum = 0
    for value in inputs:
        x = value - max_x
        if x < x_min:
            x = x_min
        exp_value = exp_taylor7_q16(x)
        probs.append(exp_value)
        exp_sum = add_wrap_i32(exp_sum, exp_value)

    if exp_sum <= 0:
        exp_sum = 1

    tmp = exp_sum
    shift = 0
    while tmp > (1 << 16):
        tmp >>= 1
        shift += 1

    return [value >> shift for value in probs], shift


def reference_probs_pwl_recip_q16(n: int) -> tuple[list[int], int]:
    inputs = [input_value_q16(i) for i in range(n)]
    max_x = max(inputs)
    exps = [exp_pwl_q16(value - max_x) for value in inputs]
    sum_q16 = u32(sum(exps)) or 1
    inv_sum = recip_sum_q2_30(sum_q16)
    probs = [u32((int(value) * inv_sum) >> 30) for value in exps]
    shift = sum_q16.bit_length() - 1 - 16
    return probs, shift


def reference_probs_q16(n: int, routine_id: int) -> tuple[list[int], int]:
    if routine_id == 0x50575243:
        return reference_probs_pwl_recip_q16(n)
    return reference_probs_taylor_shift_q16(n)


def checksum_probs(probs: list[int], n: int) -> int:
    acc = u32(0x9E3779B9 ^ n)
    for prob in probs:
        acc = u32(acc ^ u32(u32(prob) + 0x9E3779B9 + u32(acc << 6) + (acc >> 2)))
    return acc


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    release_root = script_dir.parent.parent
    parser = argparse.ArgumentParser(
        description="Check ARM small-N probability probes against the RV32I/M Q16.16 reference."
    )
    parser.add_argument(
        "--raw-log",
        type=Path,
        default=release_root / "verification" / "results" / "arm_cortex_a9_softmax_baseline_xsdb.log",
        help="Raw XSDB log containing the ARM JSON result block.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=release_root / "verification" / "results" / "arm_cortex_a9_softmax_probability_match.csv",
        help="Output CSV for bit-for-bit probability comparison.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = extract_json_block(args.raw_log.read_text(encoding="ascii"))
    routine_id = int(result.get("metadata", {}).get("routine_id", 0x54534846))
    probes = result.get("probes", [])
    if not probes:
        raise SystemExit("No probability probes found in raw log; rerun the ARM benchmark with result version >= 2.")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    mismatches: list[tuple[int, int]] = []
    checksum_mismatches: list[int] = []

    for probe in probes:
        n = int(probe["n"])
        prob_count = int(probe["prob_count"])
        arm_probs = [int(value) for value in probe["probs_q16"][:prob_count]]
        ref_probs, shift = reference_probs_q16(n, routine_id)
        ref_checksum = checksum_probs(ref_probs, n)
        arm_checksum = int(probe["checksum"])
        if arm_checksum != ref_checksum:
            checksum_mismatches.append(n)

        for index, (arm_prob, ref_prob) in enumerate(zip(arm_probs, ref_probs)):
            match = arm_prob == ref_prob
            if not match:
                mismatches.append((n, index))
            rows.append(
                {
                    "n": n,
                    "index": index,
                    "arm_prob_q16": arm_prob,
                    "rv32im_prob_q16": ref_prob,
                    "match": match,
                    "shift": shift,
                    "arm_probe_checksum": arm_checksum,
                    "rv32im_probe_checksum": ref_checksum,
                }
            )

    with args.csv.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "n",
                "index",
                "arm_prob_q16",
                "rv32im_prob_q16",
                "match",
                "shift",
                "arm_probe_checksum",
                "rv32im_probe_checksum",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} probability rows to {args.csv}")
    print(f"Probability mismatches: {len(mismatches)}")
    print(f"Checksum mismatches: {len(checksum_mismatches)}")
    if mismatches or checksum_mismatches:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
