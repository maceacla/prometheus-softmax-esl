# PYNQ Linux Verification Flow

This directory contains the preferred board workflow for the release artifact.
It assumes the PYNQ-Z1 is booted into PYNQ Linux and the repository has been
copied to the board.

The flow does not depend on PYNQ `Overlay` device discovery. It programs the PL
through the Linux FPGA manager and accesses the AXI BRAM/GPIO windows through
root `/dev/mem`.

## Six-Point PL Regression

Run on the board from the repository root:

```bash
sudo python3 verification/pynq/run_six_point_regression.py \
  --bit bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program-dir verification/pynq/programs \
  --csv verification/results_pynq_linux/six_point_pl_regression.csv \
  --json verification/results_pynq_linux/six_point_pl_regression.json \
  --timeout 5
```

Expected cycles for `N={2,8,32,64,128,256}` are
`{229,232,250,274,322,418}`.

## ARM Cortex-A9 Linux Baseline

Run on the board from the repository root:

```bash
gcc -O3 -std=c11 verification/pynq/arm_softmax_linux_bench.c \
  -o /tmp/arm_softmax_linux_bench
/tmp/arm_softmax_linux_bench 100000 \
  > verification/results_pynq_linux/arm_softmax_linux_six_point_100k.csv
```

The program runs both Taylor+shift and matched PWL+reciprocal routines using
the same synthetic ramp input family as the PL regression.

## CSV Replay

`replay_softmax_csv.py` replays rows in the common board-input format:

```text
row_index,label_id,logit_q16_0,...,logit_q16_N-1
```

Example:

```bash
sudo python3 verification/pynq/replay_softmax_csv.py \
  --bit bitstream/pynq_z1/prometheus_pynq_z1.bit \
  --program verification/pynq/programs/softmax_accel_soc_n128.txt \
  --input-csv <input.csv> \
  --output-csv <output.csv> \
  --n 128 \
  --timeout 5
```

Compact PYNQ Linux result summaries are staged in
`verification/results_pynq_linux/`. Large raw replay CSVs are intentionally
ignored.

`programs/` contains prebuilt RV32I/M hex images for `N=1..128` plus `N=256`.
These cover Workload A (`N=35`), Workload B causal rows (`N=1..128`), and the
six-point PL regression.

## Workload A Replay

After `workloads/classifier/workload_a_three_path.py prepare`, run from
`workloads/classifier`:

```bash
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

## Workload B Full-Causal Replay

After `workloads/attention/workload_b_extensions.py track2-full-causal-prepare`,
run from the repository root:

```bash
sudo python3 verification/pynq/replay_track2_full_causal.py \
  --run-id track2_distilgpt2_wikitext_n128_s1000 \
  --resume
```

Then run the existing Workload B finalizer from `workloads/attention`.
