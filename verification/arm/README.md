# ARM Cortex-A9 Softmax Baseline

This directory contains the legacy PYNQ-Z1 ARM PS baseline loaded through
XSDB/JTAG. The preferred ARM baseline for the paper is now the PYNQ Linux
userspace benchmark in `verification/pynq/arm_softmax_linux_bench.c`.

The benchmark is a bare-metal Cortex-A9 ELF loaded through XSDB/JTAG. The ELF
and result block are placed in Zynq OCM by default so the ARM baseline does not
depend on PYNQ Linux or a working DDR debug-download path. It supports two
Q16.16 routines:

- Taylor+shift: 7th-order Taylor exponential plus shift-based normalization.
- Matched PWL+reciprocal: the same 17-point PWL exponential and 16-segment
  Q2.30 reciprocal formulation used by the hardware.

Neither routine calls `libm`.

The benchmark uses the ARM PMU cycle counter and sweeps `N = 2..256` in one
run, averaging 1000 invocations per `N`. The original minimal JTAG run did not
execute with the normal MMU/cache state, so its timings are retained for
provenance and diagnostics rather than as the paper ARM comparison.

## Preferred PYNQ Linux Baseline

Run on the booted PYNQ-Z1:

```bash
gcc -O3 -std=c11 verification/pynq/arm_softmax_linux_bench.c \
  -o /tmp/arm_softmax_linux_bench
/tmp/arm_softmax_linux_bench 100000 \
  > verification/results_pynq_linux/arm_softmax_linux_six_point_100k.csv
```

Key PYNQ Linux results:

| Routine | N | ARM latency | Coprocessor latency | Coprocessor speedup |
|---|---:|---:|---:|---:|
| Taylor+shift | 128 | 21.111 us | 3.824 us | 5.52x |
| Taylor+shift | 256 | 42.028 us | 4.964 us | 8.47x |
| PWL+reciprocal | 128 | 10.270 us | 3.824 us | 2.69x |
| PWL+reciprocal | 256 | 20.143 us | 4.964 us | 4.06x |

See
`verification/results_jtag_timing_diagnostic/proper_jtag_vs_pynq_arm_timing_report.md`
for the cache-state diagnostic.

## Taylor+Shift Baseline

Build and run:

```bash
cd verification/arm
python3 sweep_arm_softmax_jtag.py --build
```

If a hardware run completed but the wrapper was interrupted before writing the
merged CSV, regenerate the CSV from the saved raw log:

```bash
python3 sweep_arm_softmax_jtag.py --from-raw-log
```

Outputs are written under `verification/results/`:

- `arm_cortex_a9_softmax_baseline.csv`

Legacy minimal-JTAG results:

- `N=128`: ARM `68.188612 us`, coprocessor `3.823750 us`, speedup `17.833x`.
- `N=256`: ARM `135.004711 us`, coprocessor `4.963750 us`, speedup `27.198x`.

## Matched PWL+Reciprocal Baseline

Build and run:

```bash
cd verification/arm
SOFTMAX_ROUTINE=1 python3 sweep_arm_softmax_jtag.py --build \
  --csv ../results/arm_cortex_a9_softmax_matched_pwl_baseline.csv \
  --raw-log ../results/arm_cortex_a9_softmax_matched_pwl_baseline_xsdb.log
```

Outputs are written under `verification/results/`:

- `arm_cortex_a9_softmax_matched_pwl_baseline.csv`

Legacy minimal-JTAG results:

- `N=128`: ARM `48.046611 us`, coprocessor `3.823750 us`, speedup `12.565x`.
- `N=256`: ARM `93.550564 us`, coprocessor `4.963750 us`, speedup `18.847x`.

## Notes

The CSV merges ARM measurements with the existing Prometheus coprocessor sweep
and reports `coprocessor_over_arm_speedup = ARM latency / coprocessor latency`.

The Taylor+shift baseline is the representative naive embedded implementation
used to show numerical failure. The matched PWL+reciprocal baseline is the
methodology control: it fixes the numerical behavior in software but remains
slower than the coprocessor.
