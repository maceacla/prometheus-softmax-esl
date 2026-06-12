# Proper JTAG versus PYNQ Linux ARM Timing Diagnostic

## Question

Would a properly initialized JTAG bare-metal run match the PYNQ Linux ARM timing, or was the original JTAG result inherently slower?

## Short Answer

Yes. Once JTAG bare-metal enables the Cortex-A9 MMU, D-cache, I-cache, branch prediction, and normal cached memory attributes, the ARM timing matches PYNQ Linux closely. The original slow JTAG timing was an artifact of running a minimal uncached bare-metal environment, not a property of the ARM core or the Softmax arithmetic.

The corrected JTAG run used the same matched PWL+reciprocal Softmax routine and kept the result block in high OCM mapped uncached/device so XSDB could read it back cleanly. The timed Softmax loop still used cached code/data.

## Classic Six-Point Comparison

| N | Old JTAG uncached (us) | PYNQ Linux (us) | Proper JTAG cached (us) | Old/PYNQ | Proper/PYNQ | Sum match |
|---:|---:|---:|---:|---:|---:|:---|
| 2 | 3.334528 | 0.535064 | 0.441011 | 6.232x | 0.824x | yes |
| 8 | 5.386528 | 1.012521 | 0.873014 | 5.320x | 0.862x | yes |
| 32 | 13.918528 | 2.871302 | 2.748005 | 4.847x | 0.957x | yes |
| 64 | 25.294588 | 5.342766 | 5.169005 | 4.734x | 0.967x | yes |
| 128 | 48.046611 | 10.269601 | 9.969005 | 4.679x | 0.971x | yes |
| 256 | 93.550564 | 20.142556 | 19.548005 | 4.644x | 0.970x | yes |

## Cache-Control Isolation

| Variant | N=128 latency (us) | N=256 latency (us) | CPU state |
|---|---:|---:|---|
| Old JTAG default | 48.046611 | 93.550564 | minimal JTAG bare-metal, MMU/D-cache/I-cache state not recorded |
| JTAG + ps7_init | 47.934076 | 92.862001 | ps7_init, MMU/D-cache/I-cache/BPU off |
| JTAG + ps7_init + I-cache/BPU | 35.946370 | 70.808158 | ps7_init, I-cache+BPU on, MMU/D-cache off |
| JTAG + ps7_init + MMU/D-cache/I-cache/BPU | 9.969005 | 19.548005 | ps7_init, MMU+D-cache+I-cache+BPU on, high-OCM uncached result block |
| PYNQ Linux | 10.269601 | 20.142556 | PYNQ Linux userspace wall-clock baseline, 100k iterations |

## Interpretation

- `ps7_init` alone does not fix the timing. It leaves SCTLR with MMU, D-cache, I-cache, and branch prediction off for this benchmark path.
- I-cache and branch prediction help, but still leave the run about 3.5x slower than PYNQ at N=128.
- Enabling MMU plus D-cache with Zynq-style cached memory attributes brings JTAG within a few percent of PYNQ Linux.
- The probability sums and probe outputs match across old JTAG, proper JTAG, and PYNQ Linux for the matched PWL+reciprocal routine, so the discrepancy was timing/runtime state, not arithmetic correctness.

## Paper Consequence

Using the old uncached JTAG ARM baseline gives coprocessor-over-ARM speedups of 12.57x at N=128 and 18.85x at N=256.
Using PYNQ Linux gives 2.69x at N=128 and 4.06x at N=256.
Using the corrected cached JTAG baseline gives 2.61x at N=128 and 3.94x at N=256.

Therefore the fairest ARM baseline is PYNQ Linux or the corrected cached JTAG run, not the original minimal JTAG run. If the paper currently reports the old JTAG-derived ARM speedups, those values are inflated by the uncached bare-metal setup and should be revised.

## Artifacts

- Final comparison CSV: `jtag_vs_pynq_proper_cache_comparison.csv`
- Corrected JTAG 10k CSV: `jtag_psinit_skipreset_mmu_dcache_xilattrs_highocm_result_pwl_10k.csv`
- Corrected JTAG XSDB log: `jtag_psinit_skipreset_mmu_dcache_xilattrs_highocm_result_pwl_10k_xsdb.log`
- Corrected JTAG audit: `jtag_psinit_skipreset_mmu_dcache_xilattrs_highocm_result_pwl_10k_audit.md`
- PYNQ Linux comparison CSV: `../results_pynq_linux/arm_softmax_linux_six_point_100k.csv`
