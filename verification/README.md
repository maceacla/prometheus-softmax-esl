# Verification

This directory contains the regression and measurement flow used by the ESL
paper.

Subdirectories:

- `testbench/` - HLS C simulation and co-simulation testbenches.
- `pynq/` - PYNQ Linux runners for PL regression, workload replay, and ARM
  userspace timing.
- `jtag/` - pure JTAG board runner and N-sweep scripts.
- `arm/` - legacy bare-metal ARM Cortex-A9 baseline loaded through XSDB/JTAG.
- `results/` - FPGA sweeps, ARM baselines, lookup characterization, and compact summaries.
- `results_pynq_linux/` - compact PYNQ Linux rerun summaries and CSVs.
- `results_jtag_timing_diagnostic/` - diagnostic comparison explaining the old
  uncached JTAG ARM timing.
- `data/` - cleaned report data used by the class report and ESL draft.

## FPGA N-Sweep

Preferred PYNQ Linux six-point run:

```bash
sudo python3 pynq/run_six_point_regression.py \
  --bit ../bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program-dir pynq/programs \
  --csv results_pynq_linux/six_point_pl_regression.csv \
  --json results_pynq_linux/six_point_pl_regression.json \
  --timeout 5
```

Single legacy JTAG board run:

```bash
cd jtag
./run_prometheus_soc_jtag.sh --n 128
```

When `--program` is not supplied, the wrapper builds a matching temporary
RISC-V firmware image for the requested `--n` value. This matters because the
firmware writes the accelerator `N` register from a compile-time constant.

Full N sweep:

```bash
cd jtag
python3 sweep_prometheus_soc_jtag.py --n-start 2 --n-end 256 --n-step 2
```

The ESL paper currently depends on the fixed regression points:
`N = {2, 8, 32, 64, 128, 256}` with cycles
`{229, 232, 250, 274, 322, 418}`.
The synthetic sweep input is `logit_q16[i] = q16(0.3 * (i + 1))`, matching
the ARM/RV32I baseline input family.

Measured results are stored in:

- `results/prometheus_soc_n_sweep.csv`
- `results/prometheus_soc_n_sweep_regression.csv`
- `results/fig3_synthetic_n_sweep_data.csv`
- `results/hls_csim_matched_ramp_check.csv`

## Lookup Characterization

```bash
python3 verification/characterize_lookup.py
```

Key result:

- exp clamp: `K = 8`
- max relative PWL exp error: `4.026707%`
- reciprocal table input: normalized mantissa range `[1, 2)`
- reconstructed `N=2..256` denominators remain inside the reciprocal range
- reconstructed denominators use the same `q16(0.3 * (i + 1))` synthetic ramp
  as the N-sweep

Measured outputs are stored in:

- `results/lookup_characterization_summary.json`
- `results/lookup_exp_error_sweep.csv`
- `results/lookup_denominator_coverage.csv`

## ARM Cortex-A9 Baselines

The preferred ARM baseline uses PYNQ Linux userspace on the Cortex-A9. It is the
fair deployed-Zynq PS comparison because Linux runs with normal MMU/cache state.

```bash
gcc -O3 -std=c11 pynq/arm_softmax_linux_bench.c -o /tmp/arm_softmax_linux_bench
/tmp/arm_softmax_linux_bench 100000 \
  > results_pynq_linux/arm_softmax_linux_six_point_100k.csv
```

Key PYNQ Linux speedup results:

| Routine | N=128 speedup | N=256 speedup |
|---|---:|---:|
| Taylor+shift ARM | 5.521x | 8.467x |
| Matched PWL+reciprocal ARM | 2.686x | 4.058x |

The `arm/` directory keeps the legacy bare-metal JTAG benchmark. It is useful
for controlled diagnostics, but the original uncached JTAG timing is not the
paper ARM baseline.

Taylor+shift software baseline:

```bash
cd verification/arm
python3 sweep_arm_softmax_jtag.py --build
```

Matched PWL+reciprocal software baseline:

```bash
cd verification/arm
SOFTMAX_ROUTINE=1 python3 sweep_arm_softmax_jtag.py --build \
  --csv ../results/arm_cortex_a9_softmax_matched_pwl_baseline.csv \
  --raw-log ../results/arm_cortex_a9_softmax_matched_pwl_baseline_xsdb.log
```

Old minimal-JTAG speedup results, retained for provenance:

| Routine | N=128 speedup | N=256 speedup |
|---|---:|---:|
| Taylor+shift ARM | 17.833x | 27.198x |
| Matched PWL+reciprocal ARM | 12.565x | 18.847x |
