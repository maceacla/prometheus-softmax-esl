# Firmware

This directory contains the RISC-V firmware loaded into shared BRAM before each
Prometheus SoC run.

Files:

- `softmax_accel_soc.c` - configures the accelerator MMIO registers and polls completion.
- `softmax_accel_soc.txt` - prebuilt RV32I/M hex image used by the JTAG runner.
- `build_kernel.sh` - helper for rebuilding a firmware image with `riscv64-unknown-elf-gcc`.

Accelerator MMIO map inside the RISC-V address space:

| Address | Register |
|---------|----------|
| `0x7000` | AP control |
| `0x7004` | input buffer base |
| `0x7008` | probability output base |
| `0x700c` | debug buffer base |
| `0x7010` | vector length N |

The default firmware places inputs at `0x4000`, outputs at `0x5000`, and debug
words at `0x6000`.

