# Prometheus Softmax PYNQ-Linux Reproduction Report

Date: 2026-06-06

## Scope

This rerun used the booted PYNQ-Z1 at `xilinx@<board-ip>` instead of the earlier
JTAG/XSDB flow. The measurement scope stayed on the original six regression
points:

```text
N = {2, 8, 32, 64, 128, 256}
```

No expanded even-N sweep was used for the PYNQ-Linux result.

## Board Path

SSH access works with the PYNQ Linux image. PYNQ Python imports successfully,
but `Overlay`/device discovery reports `No Devices Found`. The working Linux
path is therefore:

- program the PL with Linux FPGA manager;
- access AXI BRAM/GPIO through root `/dev/mem`;
- drive the same BRAM/input/probability/status map used by the JTAG scripts.

Board context is saved in `pynq_linux_board_context.txt`.

Key command pattern:

```bash
ssh xilinx@<board-ip>
cd <repo>
sudo python3 verification/pynq/run_six_point_regression.py \
  --bit bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program-dir verification/pynq/programs \
  --csv verification/results_pynq_linux/six_point_pl_regression.csv \
  --json verification/results_pynq_linux/six_point_pl_regression.json \
  --timeout 5
```

## Six-Point PL Regression

The PYNQ-Linux PL run matches the existing JTAG regression exactly for cycles
and probability sums.

| N | Cycles | PL latency (us) | Probability sum |
|---:|---:|---:|---:|
| 2 | 229 | 2.719375010 | 1.007415771484375 |
| 8 | 232 | 2.755000010 | 1.002990722656250 |
| 32 | 250 | 2.968750011 | 0.999816894531250 |
| 64 | 274 | 3.253750012 | 0.999542236328125 |
| 128 | 322 | 3.823750014 | 0.999099731445312 |
| 256 | 418 | 4.963750019 | 0.998077392578125 |

Artifact:

- `six_point_pl_regression.csv`

## ARM Cortex-A9 Linux Baseline

The ARM baseline was compiled on the PYNQ-Z1 with GCC and timed with
`clock_gettime(CLOCK_MONOTONIC)`. The preferred run uses 100,000 iterations per
point.

At the paper-relevant sizes:

| Routine | N | ARM avg (us) | PL latency (us) | PL over ARM |
|---|---:|---:|---:|---:|
| Taylor+shift | 128 | 21.111346740 | 3.823750014 | 5.521111x |
| Taylor+shift | 256 | 42.027769360 | 4.963750019 | 8.466939x |
| PWL+reciprocal | 128 | 10.269600790 | 3.823750014 | 2.685741x |
| PWL+reciprocal | 256 | 20.142555720 | 4.963750019 | 4.057931x |

This Linux userspace ARM baseline is much faster than the earlier bare-metal
JTAG/PMU baseline. If the paper switches to this Linux methodology, the ARM
speedup claims should be revised downward.

Artifact:

- `arm_softmax_linux_six_point_100k.csv`

## Lookup And Normalization

The six-point mechanism check confirms the expected split:

- Taylor+shift uses clamped `x >= -8` seventh-order Q16.16 Taylor exp plus
  next-power-of-two shift normalization.
- The matched/PL path uses clamped 17-point PWL exp, 64-bit accumulation, and a
  16-segment reciprocal table.

For the PWL/PL path over the six points:

- exp denominator range: `1.7486724853515625` to `3.96441650390625`;
- reciprocal normalized mantissa range: `1.7486572265625` to
  `1.982208251953125`;
- probability-sum range: `0.998077392578125` to `1.007415771484375`.

Artifact:

- `six_point_lookup_normalization_summary.json`

## Workload A

Speech Commands V2 DS-CNN Workload A was rerun through PYNQ Linux using the
saved 11,005-row Q16.16 logits from the full local backup. The PL output is
bit-exact with the matched PWL+reciprocal software control.

At `tau = 0.7`:

| Path | Accepted fraction |
|---|---:|
| FP reference | 0.7648341662880509 |
| PYNQ-Linux PL coprocessor | 0.7649250340754202 |
| Matched PWL+reciprocal software | 0.7649250340754202 |
| Taylor+shift software | 0.5769195820081781 |

PL cycles are fixed at 254 for `N=35`. The probability-sum range is
`0.9878387451171875` to `1.0097808837890625`, matching the previous JTAG result.

Artifacts:

- `workload_a_pynq_linux_raw.csv`
- `workload_a_pynq_linux_threshold_curves.csv`
- `workload_a_pynq_linux_threshold_curves.png`
- `workload_a_pynq_linux_summary.json`

## Workload B

The available 1000-context DistilGPT2/WikiText-2 artifacts were reused. The
12,000-row `N=128` final-token replay was rerun through PYNQ Linux and is
bit-exact with the previous JTAG replay:

- rows: 12,000;
- cycles: 322 for every row;
- probability-sum range: `0.986785888671875` to `1.0095367431640625`;
- nonzero Q16 differences versus prior JTAG replay: 0.

The representative variable-N subset was also rerun for
`N={1,2,4,8,16,32,64,128}`, 100 rows per N. All variable-N outputs are bit-exact
with the previous replay artifacts.

The full causal Workload B replay was then run through PYNQ Linux for every
causal row length `N=1..128`. For each row length, the board processed all 1000
contexts and 12 heads, giving 12,000 rows per `N` and 1,536,000 total FPGA
Softmax rows.

Full causal board replay result:

- total rows: 1,536,000;
- full causal coverage: true;
- max Q16 difference versus matched PWL+reciprocal: 0;
- nonzero Q16 differences versus matched PWL+reciprocal: 0;
- mean/median/p95/max L1 versus FP: `0.016629 / 0.010881 / 0.049211 / 0.080482`;
- weighted mean cycles per row: `276.1015625`;
- probability-sum min/mean/max: `0.9867706298828125 / 1.0019385927816231 / 1.010009765625`;
- sum of per-`N` board elapsed time: 7,881 seconds.

The existing 1000-context local task metrics remain:

| Path | Cross-entropy | Perplexity |
|---|---:|---:|
| FP | 4.740314222335815 | 114.47016511226869 |
| PWL+reciprocal | 4.739244752883911 | 114.34780820767482 |
| Taylor+shift | 4.750528073310852 | 115.64533762183649 |

Artifacts:

- `workload_b_final_token_pynq_linux_raw.csv`
- `workload_b_final_token_pynq_linux_summary.json`
- `workload_b_varn_n*_pynq_linux_raw.csv`
- `workload_b_pynq_linux_summary.json`
- `workload_b_pynq_linux_metrics.csv`
- `workload_b_pynq_linux_l1_perplexity.png`
- `workload_b_pynq_linux_varn_timing.csv`
- `workload_b_pynq_linux_varn_timing.png`
- `workload_b_full_causal_raw/track2_full_causal_n*_pynq_linux_raw.csv`
- `workload_b_full_causal_raw/full_causal_pynq_linux_runs.csv`
- `workload_b_full_causal_pynq_linux_summary.json`
- `workload_b_full_causal_pynq_linux_audit.md`
- `workload_b_full_causal_pynq_linux_per_n.csv`
- `workload_b_full_causal_pynq_linux_per_n.png`
- `workload_b_full_causal_pynq_linux_per_n.pdf`

## Conclusion

PYNQ Linux confirms the PL-side correctness of the previous JTAG flow:

- six-point PL cycles and sums match exactly;
- Workload A PL output is bit-exact with matched PWL software and reproduces
  the previous threshold result;
- Workload B final-token, variable-N, and full causal PL replays are bit-exact
  with the matched PWL+reciprocal arithmetic path.

The only result that changes materially under the Linux methodology is the ARM
baseline speedup. The Cortex-A9 Linux userspace baseline is faster than the old
bare-metal/JTAG PMU baseline, so any paper revision that adopts the PYNQ-Linux
ARM result should update the ARM speedup values.
