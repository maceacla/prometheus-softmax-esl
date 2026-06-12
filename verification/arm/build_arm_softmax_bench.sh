#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$script_dir/build"
mkdir -p "$build_dir"

arm-none-eabi-gcc \
  -mcpu=cortex-a9 \
  -marm \
  -ffreestanding \
  -fno-builtin \
  -fno-tree-loop-distribute-patterns \
  -nostdlib \
  -nostartfiles \
  -O2 \
  -Wall \
  -Wextra \
  -DARM_CPU_HZ="${ARM_CPU_HZ:-666666667u}" \
  -DSOFTMAX_ITERS="${SOFTMAX_ITERS:-1000u}" \
  -DINPUT_MODE="${INPUT_MODE:-0u}" \
  -DSOFTMAX_ROUTINE="${SOFTMAX_ROUTINE:-0u}" \
  -DARM_ENABLE_ICACHE_BPU="${ARM_ENABLE_ICACHE_BPU:-0u}" \
  -DARM_ENABLE_MMU_DCACHE="${ARM_ENABLE_MMU_DCACHE:-0u}" \
  -DRESULT_BASE="${RESULT_BASE:-0x00020000u}" \
  -T "$script_dir/linker.ld" \
  "$script_dir/startup.S" \
  "$script_dir/arm_softmax_bench.c" \
  -lgcc \
  -o "$build_dir/arm_softmax_bench.elf"

arm-none-eabi-size "$build_dir/arm_softmax_bench.elf"
