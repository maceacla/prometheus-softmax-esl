# HLS Source

This directory contains the Vitis HLS source for the integrated Prometheus SoC.

Files:

- `riscv32i.cc` - HLS RV32I/M soft CPU and MMIO decode.
- `riscv32i.h` - common HLS types, memory sizing, and Softmax accelerator declaration.
- `softmax_accel_hls.cc` - Q16.16 Softmax accelerator datapath.
- `hls_config.cfg` - Vitis HLS configuration for top function `prometheus_soc`.

The accelerator uses max-subtraction, a 17-point piecewise-linear exp2 lookup,
a 64-bit accumulated denominator, and a 16-segment Q2.30 reciprocal
normalization path. The SoC exposes a single HLS top named `prometheus_soc`.

Build from this directory:

```bash
vitis-run --mode hls --config hls_config.cfg --work_dir Prometheus_SoC
```

