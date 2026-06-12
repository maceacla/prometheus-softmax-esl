# Bitstream

This directory contains the PYNQ-Z1 deployment artifacts.

Subdirectories:

- `pynq_z1/` - prebuilt `.bit`, `.hwh`, and `ps7_init.tcl`.
- `vivado/` - scripts and wrapper needed to rebuild the PYNQ-Z1 overlay.

The current prebuilt bitstream was generated for:

- Board: Digilent PYNQ-Z1
- FPGA: `xc7z020clg400-1`
- Fabric clock: 84.211 MHz

The JTAG runner uses:

- `pynq_z1/prometheus_pynq_z1.bit`
- `pynq_z1/ps7_init.tcl`

Checksums for the staged bitstream artifacts are in `SHA256SUMS`.

To rebuild after regenerating HLS RTL:

```bash
cd vivado
./rebuild_pynq_z1_bitstream.sh
```
