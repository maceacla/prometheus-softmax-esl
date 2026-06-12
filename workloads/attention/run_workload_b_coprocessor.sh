#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
release_root="$(cd "$script_dir/../.." && pwd)"
tcl_script="$script_dir/run_workload_b_coprocessor.tcl"

workload_n="${WORKLOAD_B_N:-64}"
input_csv="${WORKLOAD_B_INPUT_CSV:-$script_dir/cache/workload_b_coprocessor_inputs.csv}"
output_csv="${WORKLOAD_B_OUTPUT_CSV:-$script_dir/results/workload_b_coprocessor_probs.csv}"

if [[ ! "$workload_n" =~ ^[0-9]+$ ]] || ((workload_n < 1 || workload_n > 256)); then
  echo "WORKLOAD_B_N must be an integer in [1, 256], got '$workload_n'." >&2
  exit 1
fi

if [[ ! -f "$input_csv" ]]; then
  echo "Input CSV not found: $input_csv" >&2
  exit 1
fi

candidate_bins=()
if [[ -n "${XSDB_BIN:-}" ]]; then
  candidate_bins+=("$XSDB_BIN")
fi
if [[ -n "${XILINX_VIVADO:-}" ]]; then
  candidate_bins+=("$XILINX_VIVADO/bin/xsdb")
fi
candidate_bins+=(
  "/tools/Xilinx/Vivado/2025.1/bin/xsdb"
)

if command -v xsdb >/dev/null 2>&1; then
  candidate_bins+=("$(command -v xsdb)")
fi

xsdb_bin=""
for candidate in "${candidate_bins[@]}"; do
  if [[ -x "$candidate" ]]; then
    xsdb_bin="$candidate"
    break
  fi
done

if [[ -z "$xsdb_bin" ]]; then
  echo "Unable to find xsdb. Set XSDB_BIN or XILINX_VIVADO to your Xilinx install." >&2
  exit 1
fi

mkdir -p "$script_dir/cache"
program="$script_dir/cache/workload_b_softmax_n${workload_n}.txt"
if [[ ! -f "$program" || "$release_root/firmware/softmax_accel_soc.c" -nt "$program" ]]; then
  if ! command -v riscv64-unknown-elf-gcc >/dev/null 2>&1; then
    echo "riscv64-unknown-elf-gcc is required to build the N=$workload_n firmware image." >&2
    exit 1
  fi
  if ! command -v riscv64-unknown-elf-objcopy >/dev/null 2>&1; then
    echo "riscv64-unknown-elf-objcopy is required to build the N=$workload_n firmware image." >&2
    exit 1
  fi
  riscv64-unknown-elf-gcc \
    -march=rv32im \
    -mabi=ilp32 \
    -nostdlib \
    -O2 \
    -Wl,-e,main \
    -Ttext=0x0 \
    "-DN=$workload_n" \
    "$release_root/firmware/softmax_accel_soc.c" \
    -o "$script_dir/cache/workload_b_softmax_n${workload_n}.elf"
  riscv64-unknown-elf-objcopy -O binary \
    "$script_dir/cache/workload_b_softmax_n${workload_n}.elf" \
    "$script_dir/cache/workload_b_softmax_n${workload_n}.bin"
  od -An -v -tx4 "$script_dir/cache/workload_b_softmax_n${workload_n}.bin" \
    | tr -s ' ' '\n' \
    | sed '/^$/d' > "$program"
fi

exec "$xsdb_bin" "$tcl_script" \
  --bit "$release_root/bitstream/pynq_z1/prometheus_pynq_z1.bit" \
  --program "$program" \
  --input-csv "$input_csv" \
  --output-csv "$output_csv" \
  --n "$workload_n" \
  --clock-hz "${CLOCK_HZ:-84210526}" \
  --timeout-ms "${TIMEOUT_MS:-1000}" \
  "$@"
