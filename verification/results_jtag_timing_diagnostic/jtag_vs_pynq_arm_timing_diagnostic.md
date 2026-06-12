# JTAG vs PYNQ ARM Timing Diagnostic

Date: 2026-06-06

## Question

The original JTAG bare-metal ARM Cortex-A9 Softmax baseline is about 4--5x
slower than the later PYNQ Linux ARM baseline. The goal is to determine whether
the difference is numerical, timing-method related, or caused by the ARM runtime
state.

## Baseline Comparison

Source files:

- Original JTAG Taylor+shift: `verification/results/arm_cortex_a9_softmax_baseline.csv`
- Original JTAG matched PWL+reciprocal: `verification/results/arm_cortex_a9_softmax_matched_pwl_baseline.csv`
- PYNQ Linux six-point ARM run: `verification/results_pynq_linux/arm_softmax_linux_six_point_100k.csv`
- Generated comparison: `verification/results_jtag_timing_diagnostic/baseline_gap_summary.csv`
- Controlled PWL variants:
  `verification/results_jtag_timing_diagnostic/jtag_pwl_controlled_variants_summary.csv`

At the paper-relevant points:

| Routine | N | JTAG ARM us | PYNQ Linux ARM us | JTAG / PYNQ |
|---|---:|---:|---:|---:|
| Taylor+shift | 128 | 68.188612 | 21.111347 | 3.230x |
| Taylor+shift | 256 | 135.004711 | 42.027769 | 3.212x |
| PWL+reciprocal | 128 | 48.046611 | 10.269601 | 4.679x |
| PWL+reciprocal | 256 | 93.550564 | 20.142556 | 4.644x |

The arithmetic outputs match between the two paths at the checked points. For
example, the matched PWL+reciprocal path gives the same probability sums and
representative Q16.16 probabilities:

| N | JTAG sum | PYNQ sum | p_first | p_mid | p_last |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.999099731 | 0.999099731 | 5 | 5 | 16716 |
| 256 | 0.998077393 | 0.998077393 | 5 | 5 | 16534 |

Therefore the discrepancy is performance/environmental, not numerical.

## Controlled PWL Variants

The matched PWL+reciprocal path was rerun under controlled JTAG variants because
it is the paper-relevant stable formulation.

| Variant | N | ARM us | Effective cycles | CPU state |
|---|---:|---:|---:|---|
| old JTAG default | 128 | 48.046611 | 32031.074 | not recorded |
| JTAG + ps7_init | 128 | 47.934076 | 31956.051 | MMU off, D-cache off, I-cache off, BPU off |
| JTAG + ps7_init + I-cache/BPU | 128 | 35.946370 | 23964.247 | MMU off, D-cache off, I-cache on, BPU on |
| PYNQ Linux userspace | 128 | 10.269601 | 6846.401 | Linux-managed MMU/cache runtime |
| old JTAG default | 256 | 93.550564 | 62367.043 | not recorded |
| JTAG + ps7_init | 256 | 92.862001 | 61908.001 | MMU off, D-cache off, I-cache off, BPU off |
| JTAG + ps7_init + I-cache/BPU | 256 | 70.808158 | 47205.439 | MMU off, D-cache off, I-cache on, BPU on |
| PYNQ Linux userspace | 256 | 20.142556 | 13428.370 | Linux-managed MMU/cache runtime |

The `ps7_init` variant proves that the old JTAG timing is not mainly a clocking
problem. It remains essentially identical to the old JTAG baseline. The
I-cache/BPU variant improves runtime by about 25%, but it still remains about
3.5x slower than PYNQ Linux at N=128 and N=256. Therefore the remaining gap is
not explained by PS clock setup or instruction fetch alone. It is consistent
with the missing Linux-style MMU, D-cache, and normal cached memory attributes.

## Environment Difference

The JTAG benchmark is a freestanding ELF loaded into OCM:

- `verification/arm/startup.S` only disables interrupts, sets the stack pointer,
  and jumps to `main`.
- The benchmark is linked into OCM by `verification/arm/linker.ld`.
- Timing uses the ARM PMU cycle counter.
- The original XSDB runner performs `rst -system` and skips `ps7_init` by
  default.

The PYNQ Linux benchmark runs as Linux userspace:

- It uses the same C arithmetic routines.
- Timing uses `clock_gettime(CLOCK_MONOTONIC)`.
- The kernel boot path has already configured the ARM runtime environment:
  MMU, memory attributes, caches, branch prediction, scheduler, and normal
  userspace execution state.

The nominal ARM frequency is not the main explanation. The PS init script sets
`APU_FREQ` to `666666666`, and the original JTAG CSVs used `ARM_CPU_HZ =
666666667`.

## Diagnostic Harness Edits

The JTAG ARM benchmark was instrumented for controlled variants:

- `ARM_ENABLE_ICACHE_BPU=1` enables I-cache and branch prediction before timing.
- The benchmark records `SCTLR` into the unused result-header word.
- The XSDB JSON now reports `sctlr_mmu`, `sctlr_dcache`, `sctlr_icache`, and
  `sctlr_branch_prediction`.
- `sweep_arm_softmax_jtag.py` now accepts `--run-ps-init`.

These edits are diagnostic hooks. They do not change the Softmax arithmetic or
the existing row layout.

## Controlled JTAG Attempts

Attempted command:

```bash
SOFTMAX_ROUTINE=1 ARM_ENABLE_ICACHE_BPU=0 \
python3 verification/arm/sweep_arm_softmax_jtag.py --build \
  --csv verification/results_jtag_timing_diagnostic/jtag_default_pwl.csv \
  --raw-log verification/results_jtag_timing_diagnostic/jtag_default_pwl_xsdb.log \
  --audit verification/results_jtag_timing_diagnostic/jtag_default_pwl_audit.md
```

Result: XSDB selected `APU` and `ARM Cortex-A9 MPCore #0`, downloaded the ELF,
started it, then timed out waiting for the result magic at `0x00020000`.

Attempted command:

```bash
SOFTMAX_ROUTINE=1 ARM_ENABLE_ICACHE_BPU=0 \
python3 verification/arm/sweep_arm_softmax_jtag.py --build --run-ps-init \
  --timeout-ms 60000 \
  --csv verification/results_jtag_timing_diagnostic/jtag_psinit_pwl.csv \
  --raw-log verification/results_jtag_timing_diagnostic/jtag_psinit_pwl_xsdb.log \
  --audit verification/results_jtag_timing_diagnostic/jtag_psinit_pwl_audit.md
```

Result: after the failed default run, `xsdb targets` no longer exposed an
`APU`/`Cortex-A9` target. Low-level JTAG still saw the PYNQ-Z1 chain:

```text
Xilinx PYNQ-Z1 003017B846ABA
  arm_dap (idcode 4ba00477 irlen 4)
  xc7z020 (idcode 23727093 irlen 6 fpga)
```

Current visibility log:
`verification/results_jtag_timing_diagnostic/current_jtag_visibility.log`.

Additional recovery checks:

- USB still enumerates the Digilent FTDI device:
  `0403:6010 Future Technology Devices International, Ltd FT2232C/D/H`.
- `/dev/serial/by-id/usb-Digilent_Digilent_Adept_USB_Device_003017B846AB-if01-port0`
  maps to `/dev/ttyUSB1`.
- SSH to `xilinx@<board-ip>` times out after the JTAG reset.
- UART at 115200 baud is silent, including after sending a newline.
- Reducing JTAG frequency from 15 MHz to 3 MHz did not make `APU` or
  `Cortex-A9` appear in `xsdb targets`.

## Current Interpretation

The evidence supports this explanation:

1. The original JTAG and PYNQ Linux runs use the same Softmax arithmetic.
2. The PYNQ Linux timings are faster because Linux runs the ARM in a fully
   initialized CPU/runtime state.
3. The original JTAG run is a minimal post-reset bare-metal environment. It
   likely lacks some combination of MMU, memory attributes, caches, and branch
   prediction.
4. The fair paper baseline for a deployed Zynq PS comparison is therefore the
   PYNQ Linux ARM baseline, or an equivalently initialized bare-metal baseline.
   The old JTAG baseline is useful as bring-up/minimal-bare-metal context, but
   it is not the best external ARM baseline.

## Open Work

The controlled JTAG variants initially exposed a reset/debug-state problem:
after some failed runs, `xsdb targets` fell back to `DAP (APB AP transaction
error)` while low-level JTAG still saw the cable and scan chain. The existing
DAP recovery script from the PYNQ-Z1 LLM work reliably recovered the target by
selecting DAP and issuing `rst -system`. After recovery, the APU/Cortex-A9
target returned.

The successful controlled JTAG sequence was:

1. Recover DAP/APU target.
2. Run `ps7_init/ps7_post_config`.
3. Skip another `rst -system`.
4. Download the bare-metal OCM ELF.
5. Poll through the APU target, or for cache-enabled variants, wait a fixed
   interval, stop the core, and then read back the result block.

An optional MMU/D-cache diagnostic mode was also attempted. It built and fit in
OCM, but the simple first-level page-table setup destabilized XSDB readback and
left the DAP in an AP transaction error state. The DAP recovery script restored
the target afterward. This means the current diagnostic does not yet prove a
fully cache-enabled bare-metal JTAG timing. It does show that matching PYNQ
Linux requires more than `ps7_init` plus I-cache/BPU; it requires a proper
Linux-equivalent MMU/D-cache/memory-attribute setup, most likely with a DDR
linked benchmark or a more complete standalone BSP-style initialization.

## Recommendation

For the paper, use the PYNQ Linux ARM measurement as the fair deployed Zynq PS
baseline. It measures the Cortex-A9 in the runtime state a deployed PYNQ user
would actually use. The original JTAG baseline is valid as a minimal
bare-metal/debug bring-up measurement, but it underestimates ARM software
performance because it runs with MMU, D-cache, I-cache, and branch prediction
disabled.

Can JTAG be made to match PYNQ timing? In principle yes, but not with the
minimal OCM ELF used for the original baseline. The JTAG flow would need a
proper standalone runtime equivalent to Linux's CPU setup: MMU enabled,
D-cache enabled, normal cached memory attributes, clean readback handling, and
probably DDR-linked code/data. The next experiment, if this still matters, is
to build a Vitis/standalone BSP-style ARM benchmark or a hand-rolled DDR-linked
MMU/D-cache setup and compare it against the PYNQ Linux numbers.
