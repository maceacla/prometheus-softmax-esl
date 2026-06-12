#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
release_root="$(cd "$script_dir/../.." && pwd)"
tcl_script="$script_dir/run_prometheus_soc_jtag.tcl"

program_supplied=0
requested_n=""
input_count=0
show_help=0

args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --program)
      program_supplied=1
      ((i += 1))
      ;;
    --n)
      if ((i + 1 >= ${#args[@]})); then
        echo "--n requires a value." >&2
        exit 1
      fi
      requested_n="${args[$((i + 1))]}"
      ((i += 1))
      ;;
    --inputs)
      input_count=0
      for ((j = i + 1; j < ${#args[@]}; j++)); do
        if [[ "${args[$j]}" == --* ]]; then
          break
        fi
        ((input_count += 1))
      done
      ;;
    --help)
      show_help=1
      ;;
  esac
done

if ((show_help == 0 && program_supplied == 0)); then
  n_for_program=""
  if [[ -n "$requested_n" ]]; then
    n_for_program="$requested_n"
  elif ((input_count > 0)); then
    n_for_program="$input_count"
  fi

  if [[ -n "$n_for_program" && "$n_for_program" != "6" ]]; then
    if ! [[ "$n_for_program" =~ ^[0-9]+$ ]] || ((n_for_program < 1 || n_for_program > 256)); then
      echo "N must be an integer in [1, 256], got '$n_for_program'." >&2
      exit 1
    fi

    if ! command -v riscv64-unknown-elf-gcc >/dev/null 2>&1; then
      echo "riscv64-unknown-elf-gcc is required to build firmware for N=$n_for_program." >&2
      echo "Pass --program <hex-image> or install the RISC-V bare-metal toolchain." >&2
      exit 1
    fi
    if ! command -v riscv64-unknown-elf-objcopy >/dev/null 2>&1; then
      echo "riscv64-unknown-elf-objcopy is required to build firmware for N=$n_for_program." >&2
      exit 1
    fi

    generated_dir="$script_dir/generated"
    generated_base="$generated_dir/softmax_accel_soc_n${n_for_program}"
    generated_elf="${generated_base}.elf"
    generated_bin="${generated_base}.bin"
    generated_txt="${generated_base}.txt"
    firmware_src="$release_root/firmware/softmax_accel_soc.c"

    mkdir -p "$generated_dir"
    if [[ ! -f "$generated_txt" || "$firmware_src" -nt "$generated_txt" ]]; then
      riscv64-unknown-elf-gcc \
        -march=rv32im \
        -mabi=ilp32 \
        -nostdlib \
        -O2 \
        -Wl,-e,main \
        -Ttext=0x0 \
        "-DN=$n_for_program" \
        "$firmware_src" \
        -o "$generated_elf"
      riscv64-unknown-elf-objcopy -O binary "$generated_elf" "$generated_bin"
      od -An -v -tx4 "$generated_bin" | tr -s ' ' '\n' | sed '/^$/d' > "$generated_txt"
    fi

    args+=("--program" "$generated_txt")
  fi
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

exec "$xsdb_bin" "$tcl_script" "${args[@]}"
