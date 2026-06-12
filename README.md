# Q16.16 Softmax ESL Artifact

This repository is the release artifact for the Softmax coprocessor paper. It
contains the source, board bitstream, verification data, and workload scripts
needed to reproduce the paper's key measurements on a PYNQ-Z1.

## Contents

- `hls/` - Vitis HLS source for the integrated RV32I/M controller and Softmax
  coprocessor.
- `firmware/` - RV32I/M firmware loaded into BRAM for coprocessor runs.
- `verification/` - HLS, PYNQ Linux, JTAG, and ARM verification scripts plus
  compact result CSVs.
- `bitstream/` - PYNQ-Z1 bitstream, hardware handoff, PS7 init script, and
  rebuild scripts.
- `workloads/` - Workload A and Workload B scripts, compact summaries, and
  plots.
- `LICENSE`, `CITATION.cff`, `.zenodo.json` - public-release metadata.

Generated build directories, raw datasets, model caches, checkpoints, NumPy
tensors, and local virtual environments are intentionally excluded.

## Requirements

Hardware:

- Digilent PYNQ-Z1 / Zynq-7020 booted into PYNQ Linux for the preferred ARM
  baseline and workload replay flow.
- JTAG access is still useful for PL/RV32I regression and diagnostic reruns.

Board and FPGA tools:

- Vivado/Vitis 2025.1 or compatible Xilinx tools.
- `xsdb` visible on `PATH`, or `XSDB_BIN=/path/to/xsdb`, or
  `XILINX_VIVADO=/path/to/Vivado/<version>`.
- `riscv64-unknown-elf-gcc` and `riscv64-unknown-elf-objcopy` for rebuilding
  RV32I/M firmware images.
- PYNQ Linux on the board with SSH access and root permission for FPGA manager
  programming and `/dev/mem` MMIO.
- GCC on the PYNQ Linux image for the Cortex-A9 userspace baseline.

Python:

- Python 3.10 or newer.
- `numpy`, `pandas`, `matplotlib`, `scipy`, `torch`, `torchaudio`, `datasets`,
  and `transformers` for the workload scripts.

The preferred board flow uses PYNQ Linux. The PL is programmed through the Linux
FPGA manager and the AXI BRAM/GPIO windows are driven through `/dev/mem`. The
JTAG/XSDB flow remains in the repository for PL regression and for the timing
diagnostic that explains the older uncached ARM baseline.

## Reproducing The Core Measurements

Run commands from the repository root unless noted.

### 1. FPGA Cycle-Count Regression

Preferred PYNQ Linux run, executed on the board:

```bash
sudo python3 verification/pynq/run_six_point_regression.py \
  --bit bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program-dir verification/pynq/programs \
  --csv verification/results_pynq_linux/six_point_pl_regression.csv \
  --json verification/results_pynq_linux/six_point_pl_regression.json \
  --timeout 5
```

Legacy JTAG run, executed from the host:

```bash
cd verification/jtag
python3 sweep_prometheus_soc_jtag.py --n-start 2 --n-end 256 --n-step 2
```

Paper regression points:

| N | FPGA cycles |
|---:|---:|
| 2 | 229 |
| 8 | 232 |
| 32 | 250 |
| 64 | 274 |
| 128 | 322 |
| 256 | 418 |

At the measured 84.211 MHz fabric clock, these correspond to 2.719-4.964 us.
The compact result files are in `verification/results/`.
The synthetic sweep input is `logit_q16[i] = q16(0.3 * (i + 1))`, matching
the ARM/RV32I baseline input family.

### 2. Softmax Sum Sweep And Lookup Characterization

```bash
python3 verification/characterize_lookup.py
```

Expected lookup results:

- exp clamp bound: `K = 8`
- maximum relative PWL exp error: `4.026707%`
- reciprocal table input mantissa range: `[1, 2)`
- all reconstructed denominators for `N = 2..256` stay inside the reciprocal
  input range.
- reconstructed denominators use the same `q16(0.3 * (i + 1))` synthetic ramp
  as the N-sweep.

The paper also uses the synthetic N-sweep data in
`verification/results/case_a_matched_synthetic_n_sweep.csv` and the Figure 3
source data in `verification/results/fig3_synthetic_n_sweep_data.csv`. The
compact C/HLS simulation cross-check is in
`verification/results/hls_csim_matched_ramp_check.csv`.

### 3. ARM Cortex-A9 Baselines

Preferred PYNQ Linux baseline, executed on the board:

```bash
gcc -O3 -std=c11 verification/pynq/arm_softmax_linux_bench.c \
  -o /tmp/arm_softmax_linux_bench
/tmp/arm_softmax_linux_bench 100000 \
  > verification/results_pynq_linux/arm_softmax_linux_six_point_100k.csv
```

The benchmark runs both routines: Taylor+shift and matched PWL+reciprocal.
It uses `clock_gettime(CLOCK_MONOTONIC)` and 100,000 invocations per point.

Legacy JTAG baseline scripts are kept under `verification/arm/` for diagnostic
reruns. The original minimal JTAG ARM baseline did not run with the normal
MMU/cache state and should not be used as the paper ARM comparison.

Paper speedups using the PYNQ Linux ARM baseline:

| Routine | N | ARM latency | Coprocessor latency | Coprocessor speedup |
|---|---:|---:|---:|---:|
| Taylor+shift | 128 | 21.111 us | 3.824 us | 5.52x |
| Taylor+shift | 256 | 42.028 us | 4.964 us | 8.47x |
| PWL+reciprocal | 128 | 10.270 us | 3.824 us | 2.69x |
| PWL+reciprocal | 256 | 20.143 us | 4.964 us | 4.06x |

The diagnostic report
`verification/results_jtag_timing_diagnostic/proper_jtag_vs_pynq_arm_timing_report.md`
shows that a properly cache-enabled JTAG run agrees closely with PYNQ Linux.

### 4. Workload A: Confidence Thresholding

```bash
cd workloads/classifier
python3 speech_commands_workload_a.py download
python3 speech_commands_workload_a.py prepare
python3 speech_commands_workload_a.py train --epochs 12 --batch-size 512
python3 speech_commands_workload_a.py export
python3 workload_a_three_path.py prepare
sudo python3 ../../verification/pynq/replay_softmax_csv.py \
  --bit ../../bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program ../../verification/pynq/programs/softmax_accel_soc_n35.txt \
  --input-csv cache/workload_a_coprocessor_inputs.csv \
  --output-csv results/workload_a_coprocessor_raw.csv \
  --n 35 \
  --timeout 5
python3 workload_a_three_path.py finalize \
  --raw-csv results/workload_a_coprocessor_raw.csv
```

The compact staged result is
`workloads/classifier/results/workload_a_threshold_curves_matched_control.csv`.

At `tau = 0.7`, the expected accepted fractions are:

| Path | Accepted fraction |
|---|---:|
| Floating point | 76.48% |
| Coprocessor | 76.49% |
| Matched PWL+reciprocal software | 76.49% |
| Taylor+shift software | 57.69% |

Figure 4 is staged at
`workloads/classifier/plots/workload_a_threshold_curves_matched_control.png`.

### 5. Workload B: Attention Divergence And Perplexity

```bash
cd workloads/attention
python3 workload_b_extensions.py track2-prepare \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --samples 1000 \
  --sequence-length 128
python3 workload_b_extensions.py track2-full-causal-prepare \
  --run-id track2_distilgpt2_wikitext_n128_s1000
cd ../..
sudo python3 verification/pynq/replay_track2_full_causal.py \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --resume
cd workloads/attention
python3 workload_b_extensions.py track2-full-causal-finalize \
  --run-id track2_distilgpt2_wikitext_n128_s1000
```

The paper result uses DistilGPT2 on WikiText-2, block 4 of 6, fixed context
length `N = 128`, and 1000 fixed-context sequences. The full-causal board
replay sends all 1,536,000 causal Softmax rows to the PYNQ-Z1 coprocessor.

The full-causal replay command uses PYNQ Linux FPGA-manager programming plus
`/dev/mem` AXI MMIO. For single CSV replay, use
`verification/pynq/replay_softmax_csv.py` with the matching
`verification/pynq/programs/softmax_accel_soc_n<N>.txt` program for the row
length.

Expected Workload B values:

| Path | Mean L1 vs FP | Perplexity |
|---|---:|---:|
| Floating point | 0.000000 | 114.470 |
| PWL+reciprocal coprocessor | 0.016629 | 114.348 |
| Taylor+shift software | 0.297694 | 115.645 |

The compact staged summaries are in
`workloads/attention/results/track2_distilgpt2_wikitext_n128_s1000/`.
The full-causal FPGA replay summary is in
`workloads/attention/extensions/track2_distilgpt2_wikitext_n128_s1000/results/`.

## Citation

Use `CITATION.cff` for the artifact citation.

## License

This artifact is released under the MIT License. See `LICENSE`.
