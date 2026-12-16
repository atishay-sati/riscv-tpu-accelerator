#!/usr/bin/env bash
# ============================================================
# Usage:
#   ./build_mem.sh [source.c] [output.mem]
#
# Compiles any freestanding C program for the custom RV32I CPU,
# links it with crt0.S and rv32i_tpu.ld, verifies RV32I-only
# instructions, and outputs 32-bit hex words (.mem format).
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_C="${1:-$SCRIPT_DIR/program.c}"
OUT_MEM="${2:-$SCRIPT_DIR/../programs/program.mem}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "=== [1/4] Compiling C + Startup (RV32I, ilp32) ==="
riscv64-unknown-elf-gcc \
    -march=rv32i \
    -mabi=ilp32 \
    -O2 \
    -ffreestanding \
    -nostdlib \
    -fno-builtin \
    -fno-jump-tables \
    -Wall -Wextra \
    -T "$SCRIPT_DIR/rv32i_tpu.ld" \
    "$SCRIPT_DIR/crt0.S" \
    "$SRC_C" \
    -o "$WORK_DIR/program.elf"

echo "=== [2/4] Disassembly (program.elf) ==="
riscv64-unknown-elf-objdump -d -M no-aliases "$WORK_DIR/program.elf"

echo "=== [3/4] Extracting Binary Image ==="
riscv64-unknown-elf-objcopy -O binary "$WORK_DIR/program.elf" "$WORK_DIR/program.bin"

echo "=== [4/4] Formatting 32-bit Hex Words -> $OUT_MEM ==="
python3 - "$WORK_DIR/program.bin" "$OUT_MEM" << 'PY'
import struct, sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
if len(data) % 4 != 0:
    data += b"\x00" * (4 - (len(data) % 4))

words = struct.unpack(f"<{len(data)//4}I", data)
if len(words) > 1024:
    raise SystemExit(f"ERROR: Program has {len(words)} words (> 1024 IMEM depth)!")

out_path = Path(sys.argv[2])
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(f"{w:08x}" for w in words) + "\n")
print(f"SUCCESS: Wrote {len(words)} instruction words ({len(data)} bytes) to {out_path}")
PY
