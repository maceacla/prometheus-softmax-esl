#!/usr/bin/env python3
"""Run the six Prometheus Softmax regression points through PYNQ Linux.

This runner does not depend on PYNQ's Overlay device discovery. It programs the
PL through the Linux FPGA manager and accesses the AXI BRAM/GPIO windows through
/dev/mem, so it can run on a booted PYNQ-Z1 image even when PYNQ reports
"No Devices Found".
"""

from __future__ import annotations

import argparse
import csv
import json
import mmap
import os
import struct
import time
from pathlib import Path


N_POINTS = [2, 8, 32, 64, 128, 256]
CLOCK_HZ = 84_210_526

BRAM_BASE_ADDR = 0x4000_0000
CTRL_BASE_ADDR = 0x4120_0000
STATUS_BASE_ADDR = 0x4121_0000
MEM_SIZE_BYTES = 1 << 16
INPUT_BASE = 0x4000
PROB_BASE = 0x5000
DBG_BASE = 0x6000

GPIO_DATA_OFFSET = 0x0
GPIO_TRI_OFFSET = 0x4


def q16_canonical(index: int) -> int:
    """Match the C generator: q16(0.3 * (i + 1))."""
    return ((196_608 * (index + 1)) + 5) // 10


def to_u32(value: int) -> int:
    return value & 0xFFFFFFFF


def to_s32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def q16_to_float(value: int) -> float:
    return to_s32(value) / 65536.0


def words_from_hex(path: Path) -> list[int]:
    return [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]


def bit_to_bin(bit_path: Path) -> bytes:
    contents = bit_path.read_bytes()
    offset = 0
    length = struct.unpack(">h", contents[offset : offset + 2])[0]
    offset += 2 + length
    offset += 2
    while offset < len(contents):
        desc = contents[offset]
        offset += 1
        if desc in (0x61, 0x62, 0x63, 0x64):
            length = struct.unpack(">h", contents[offset : offset + 2])[0]
            offset += 2 + length
        elif desc == 0x65:
            length = struct.unpack(">i", contents[offset : offset + 4])[0]
            offset += 4
            data = contents[offset : offset + length]
            if offset + length != len(contents):
                raise RuntimeError(f"Invalid bitstream length in {bit_path}")
            words = struct.unpack(f">{len(data) // 4}I", data)
            return struct.pack(f"<{len(words)}I", *words)
        else:
            raise RuntimeError(f"Unknown bitstream header field 0x{desc:02x}")
    raise RuntimeError(f"No bitstream payload found in {bit_path}")


def program_fpga(bit_path: Path) -> None:
    if os.geteuid() != 0:
        raise PermissionError("Programming the PL through FPGA manager requires root.")
    firmware_path = Path("/lib/firmware") / f"{bit_path.stem}.bin"
    firmware_path.write_bytes(bit_to_bin(bit_path))
    flags_path = Path("/sys/class/fpga_manager/fpga0/flags")
    firmware_node = Path("/sys/class/fpga_manager/fpga0/firmware")
    if flags_path.exists():
        flags_path.write_text("0", encoding="ascii")
    firmware_node.write_text(firmware_path.name, encoding="ascii")


class DirectMMIO:
    def __init__(self, base_addr: int, length: int):
        if os.geteuid() != 0:
            raise PermissionError("/dev/mem access requires root.")
        page_size = mmap.PAGESIZE
        aligned_base = base_addr & ~(page_size - 1)
        self._offset = base_addr - aligned_base
        self._fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self._mem = mmap.mmap(
            self._fd,
            length + self._offset,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
            offset=aligned_base,
        )

    def close(self) -> None:
        self._mem.close()
        os.close(self._fd)

    def write(self, byte_addr: int, value: int) -> None:
        self._mem[self._offset + byte_addr : self._offset + byte_addr + 4] = struct.pack("<I", to_u32(value))

    def read(self, byte_addr: int) -> int:
        return struct.unpack("<I", self._mem[self._offset + byte_addr : self._offset + byte_addr + 4])[0]


class PrometheusPynq:
    def __init__(self, bit_path: Path, download: bool = True):
        if download:
            program_fpga(bit_path)
            time.sleep(0.1)
        self.bram = DirectMMIO(BRAM_BASE_ADDR, MEM_SIZE_BYTES)
        self.ctrl = DirectMMIO(CTRL_BASE_ADDR, MEM_SIZE_BYTES)
        self.status = DirectMMIO(STATUS_BASE_ADDR, MEM_SIZE_BYTES)
        self.ctrl.write(GPIO_TRI_OFFSET, 0x0)
        self.ctrl.write(GPIO_DATA_OFFSET, 0x0)
        self.status.write(GPIO_TRI_OFFSET, 0xFFFFFFFF)

    def write_word(self, byte_addr: int, value: int) -> None:
        self.bram.write(byte_addr, to_u32(value))

    def read_word(self, byte_addr: int) -> int:
        return int(self.bram.read(byte_addr))

    def write_words(self, base_addr: int, words: list[int]) -> None:
        for index, word in enumerate(words):
            self.write_word(base_addr + 4 * index, word)

    def zero_words(self, base_addr: int, count: int) -> None:
        for index in range(count):
            self.write_word(base_addr + 4 * index, 0)

    def status_word(self) -> int:
        return int(self.status.read(GPIO_DATA_OFFSET))

    def pulse_start(self) -> None:
        self.ctrl.write(GPIO_DATA_OFFSET, 0)
        self.ctrl.write(GPIO_DATA_OFFSET, 1)
        self.ctrl.write(GPIO_DATA_OFFSET, 0)

    def wait_done(self, timeout_s: float) -> int:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = self.status_word()
            if status & 0x1:
                return status
            time.sleep(0.0005)
        raise TimeoutError(f"Timed out after {timeout_s:.3f}s; status=0x{self.status_word():08x}")

    def run_n(self, n: int, program_path: Path, timeout_s: float) -> dict:
        program_words = words_from_hex(program_path)
        inputs = [q16_canonical(i) for i in range(n)]
        self.write_words(0x0, program_words)
        self.write_words(INPUT_BASE, inputs)
        self.zero_words(PROB_BASE, n)
        self.zero_words(DBG_BASE, 4)

        self.pulse_start()
        status = self.wait_done(timeout_s)
        probabilities_q16 = [to_s32(self.read_word(PROB_BASE + 4 * i)) for i in range(n)]
        prob_sum = sum(probabilities_q16) / 65536.0
        cycles = (status >> 4) & 0x0FFFFFFF
        return {
            "n": n,
            "program_words": len(program_words),
            "status_raw": status & 0xFFFFFFFF,
            "done": bool(status & 0x1),
            "idle": bool(status & 0x2),
            "ready": bool(status & 0x4),
            "busy": bool(status & 0x8),
            "cycles": cycles,
            "latency_ns": cycles * 1_000_000_000.0 / CLOCK_HZ,
            "latency_us": cycles * 1_000_000.0 / CLOCK_HZ,
            "sum": prob_sum,
            "sum_error": abs(prob_sum - 1.0),
            "debug_max_x": q16_to_float(self.read_word(DBG_BASE + 0x0)),
            "debug_sum_q16": q16_to_float(self.read_word(DBG_BASE + 0x4)),
            "debug_shift": to_s32(self.read_word(DBG_BASE + 0x8)),
            "input_first_q16": inputs[0],
            "input_last_q16": inputs[-1],
            "checksum": checksum_u32(probabilities_q16),
        }


def checksum_u32(words: list[int]) -> str:
    acc = 0x9E3779B9 ^ len(words)
    for word in words:
        value = word & 0xFFFFFFFF
        acc ^= (value + 0x9E3779B9 + ((acc << 6) & 0xFFFFFFFF) + (acc >> 2)) & 0xFFFFFFFF
        acc &= 0xFFFFFFFF
    return f"0x{acc:08x}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bit", type=Path, required=True)
    parser.add_argument("--program-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    soc = PrometheusPynq(args.bit, download=True)
    rows = []
    for n in N_POINTS:
        program_path = args.program_dir / f"softmax_accel_soc_n{n}.txt"
        row = soc.run_n(n, program_path, args.timeout)
        rows.append(row)
        print(f"N={n:3d} cycles={row['cycles']:4d} sum={row['sum']:.12f} status=0x{row['status_raw']:08x}")

    fieldnames = list(rows[0].keys())
    with args.csv.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    args.json.write_text(json.dumps(rows, indent=2), encoding="ascii")
    print(f"wrote {args.csv}")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
