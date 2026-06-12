# PYNQ Linux Rerun Summary

Date: 2026-06-06

Board access:

- Host: `xilinx@<board-ip>`
- OS: PYNQ Linux 3.0 on Zynq-7020 / Cortex-A9
- PL programming path: Linux FPGA manager
- MMIO path: root `/dev/mem`
- Note: PYNQ `Overlay` device discovery reported `No Devices Found`, so the rerun uses direct FPGA-manager programming and direct AXI MMIO.

## Six-Point PL Regression

The original regression points were rerun through booted PYNQ Linux:

| N | Cycles | PL latency (us) | Probability sum |
|---:|---:|---:|---:|
| 2 | 229 | 2.719375010 | 1.007415771484375 |
| 8 | 232 | 2.755000010 | 1.002990722656250 |
| 32 | 250 | 2.968750011 | 0.999816894531250 |
| 64 | 274 | 3.253750012 | 0.999542236328125 |
| 128 | 322 | 3.823750014 | 0.999099731445312 |
| 256 | 418 | 4.963750019 | 0.998077392578125 |

These match the existing JTAG regression artifacts exactly for cycles and probability sums at all six points.

Artifacts:

- `six_point_pl_regression.csv`
- `six_point_pl_regression.json`

## ARM Linux Baseline

The ARM Cortex-A9 Linux userspace benchmark was compiled with board GCC and timed with `clock_gettime(CLOCK_MONOTONIC)`. The 100k-iteration run is the preferred timing artifact.

Key values:

| Routine | N | ARM avg (us) | PL latency (us) | PL / ARM speedup | ARM sum |
|---|---:|---:|---:|---:|---:|
| Taylor+shift | 128 | 21.111346740 | 3.823750014 | 5.521111 | 0.675323486 |
| Taylor+shift | 256 | 42.027769360 | 4.963750019 | 8.466939 | 0.675323486 |
| PWL+reciprocal | 128 | 10.269600790 | 3.823750014 | 2.685741 | 0.999099731 |
| PWL+reciprocal | 256 | 20.142555720 | 4.963750019 | 4.057931 | 0.998077393 |

The PYNQ Linux ARM baseline is faster than the previous bare-metal/JTAG PMU baseline. This is expected for optimized Linux userspace with normal cache behavior, but it changes the ARM speedup numbers if the paper is updated to use this baseline.

Artifacts:

- `arm_softmax_linux_six_point.csv`
- `arm_softmax_linux_six_point_100k.csv`
- `pynq_linux_board_context.txt`

## Workload Replay Status

A generic PYNQ-Linux replay script was added:

- `verification/pynq/replay_softmax_csv.py`

It consumes the same CSV row format as the old XSDB workload replay scripts:

```text
row_index,label_id,logit_q16_0,...,logit_q16_N-1
```

Smoke test:

- `N=8`
- Result: 232 cycles, sum `1.00299072265625`
- This matches the six-point PL result.

Workload A was rerun through PYNQ Linux using the saved 11,005-row Speech
Commands Q16.16 logit CSV from the full local backup. The PYNQ-Linux PL output
is bit-exact with the matched PWL+reciprocal software control, and the
`tau=0.7` accepted fractions match the previous result:

- FP reference: 0.7648341662880509
- PYNQ-Linux PL coprocessor: 0.7649250340754202
- matched PWL+reciprocal software: 0.7649250340754202
- Taylor+shift software: 0.5769195820081781

Workload B final-token replay was rerun through PYNQ Linux for the 1000-context
DistilGPT2 setup:

- rows: 12,000
- N: 128
- cycles: 322 for every row
- Q16 differences versus prior JTAG replay: 0

The representative variable-N subset, 100 rows each at
`N={1,2,4,8,16,32,64,128}`, was also bit-exact against the previous replay
outputs.

The full causal Workload B replay was then run through PYNQ Linux for every
causal row length `N=1..128`. For each `N`, the board processed 12,000 rows
from the 1000-context, 12-head DistilGPT2/WikiText-2 capture. The full replay
therefore covered 1,536,000 FPGA Softmax rows.

Full causal result:

- coverage: 1,536,000 / 1,536,000 rows;
- Q16 differences versus matched PWL+reciprocal arithmetic: 0;
- mean/median/p95/max L1 versus FP:
  `0.016629 / 0.010881 / 0.049211 / 0.080482`;
- weighted mean cycles per row: `276.1015625`;
- probability-sum min/mean/max:
  `0.9867706298828125 / 1.0019385927816231 / 1.010009765625`;
- sum of per-`N` board elapsed time: 7,881 seconds.

See `pynq_linux_reproduction_report.md` for the consolidated result.
