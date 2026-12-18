# RISC-V TPU Accelerator

![Neural Network Accelerator Architecture](images/Neural_Network_Accelerator_Architecture_Infographic.png)

A custom **RV32I RISC-V CPU + INT8 Tensor Processing Unit (TPU)** implemented in SystemVerilog on a **Digilent Basys 3 FPGA** (`xc7a35tcpg236-1`, `100 MHz`). The system supports both **INT8 neural network inference** and **on-chip hardware backpropagation / training from scratch** for a `784 → 128 (ReLU) → 32` Quick, Draw! classifier.

---

## Key Capabilities

- **Custom RV32I CPU (`rv32i_cpu.sv`):** Multicycle RV32I processor executing freestanding C firmware (`firmware/program.c`) compiled with `riscv64-unknown-elf-gcc` (`-march=rv32i -mabi=ilp32`).
- **Shared 8×8 Systolic Array (`systolic_array_8x8.sv`):** 64 INT8 processing elements reused across forward inference, transposed backpropagation ($W_o^T \delta_o$), and outer-product gradient generation ($\delta a^T$).
- **8-Bank Parallel Weight Memory (`tpu_top.sv`):** 104,448 INT8 weights (`784×128 + 128×32`) distributed across 8 banks per layer for 8-byte/cycle parallel access and in-place runtime updates.
- **On-Chip Hardware Backpropagation (`tpu_training_controller.sv`):**
  - Autonomous 32-class quantized Softmax + Cross-Entropy (`output_error_buffer` + `hidden_error_buffer` in distributed LUTRAM, `0` extra BRAM).
  - 24-bit LFSR stochastic rounding, 8-preset learning-rate ladder (`shifts 10/11` down to `17/18`), and stochastic L2 weight decay.
  - Hardware zero-mean `[-15..+15]` blank-slate randomizer (`0xCC`) for training from absolute zero.
- **High-Speed CNN-Compatible UART Pipeline (`uart_tpu_system.sv`):**
  - `3,000,000` baud (`3 MBaud`) UART with an **8-slot Ping-Pong input ring buffer** (`0` extra BRAM) and **8-byte bitmask sparse decompression** (`0xAD` / `0xBD`) alongside raw dense (`0xAA` / `0xAB`) and interactive (`0xBB`) modes.
  - Forward-pass zero-tile skipping in `dense_layer_controller.sv`.

---

## Hardware Architecture

| Module | Purpose |
|---|---|
| `rtl/tpu_top.sv` | Top-level TPU, 8-bank weight/bias memories, inference FSM, runtime write ports |
| `rtl/tpu_training_controller.sv` | Pipelined hardware backpropagation, Softmax+CE, LFSR stochastic rounding & L2 decay |
| `rtl/systolic_array_8x8.sv` | 8×8 parallel MAC array (64 PEs) with selectable signed/unsigned operands |
| `rtl/systolic_pe.sv` | Individual systolic processing element |
| `rtl/dense_layer_controller.sv` | Tiled dense-layer execution with forward zero-tile skipping |
| `rtl/dense_tile_controller.sv` | Coordinates 8×8 systolic tiles and outer-product mode |
| `rtl/requantize_int8.sv` | 32-bit accumulator to INT8 requantizer |
| `rtl/rv32i_cpu.sv` | Custom multicycle RV32I CPU |
| `rtl/tpu_mmio.sv` | Memory-mapped TPU control, status, training config, and packet info registers |
| `rtl/uart_tpu_controller.sv` | UART packet parser + 8-byte bitmask sparse decompressor |
| `rtl/uart_tpu_system.sv` | Full UART + 8-slot Ping-Pong FIFO + RV32I CPU + TPU integration |

### Resource Utilization (Basys 3 `xc7a35tcpg236-1` @ `100 MHz`)
- **Block RAM:** `41 / 50` tiles (`82.00%`)
- **DSPs (`DSP48E1`):** `74 / 90` (`82.22%`)
- **Timing:** Meets `100 MHz` (`10.0 ns` period)

---

## UART Command Protocol

| Header | Payload | Mode |
|---|---|---|
| `0xAA` | `784` raw pixel bytes | Dense INT8 inference |
| `0xAD` | `98` bitmask blocks (`[mask, nonzeros...]`) | Sparse INT8 inference |
| `0xBB` | `param_byte` + `784` raw bytes | Interactive train step + re-infer |
| `0xAB` | `param_byte` + `784` raw bytes | Fast bulk train (single-forward + L2) |
| `0xBD` | `param_byte` + `98` bitmask blocks | Sparse fast bulk train (single-forward + L2) |
| `0xCC` | *(1 byte)* | Blank-slate random weight `[-15..+15]` & zero-bias init |

`param_byte[4:0]` selects `target_class` (`0..31`), and `param_byte[7:5]` selects `lr_preset` (`0..7`).

---

## Quick Start

### 1. Build RV32I Firmware (WSL2 Ubuntu)
```bash
cd firmware
./build_mem.sh
```
Outputs `programs/program.mem` using `riscv64-unknown-elf-gcc -march=rv32i -mabi=ilp32`.

### 2. Run Vivado Simulation
Key testbenches in `sim/`:
- `tb_uart_tpu_system.sv` — Baseline multi-image `0xAA` UART → CPU → TPU → UART verification
- `tb_uart_tpu_training_system.sv` — End-to-end `0xAA`, `0xBB`, and `0xCC` verification
- `tb_uart_tpu_highspeed_pipeline.sv` — `0xAD` sparse predict, 4× overlapped `0xBD` Ping-Pong burst, and forward zero-tile skipping
- `tb_tpu_train_from_scratch.sv` — Standalone TPU `0xCC` blank-slate multi-class training

### 3. Run Python Trainer / GUI (`model/`)
```powershell
# Interactive Tkinter GUI (auto-uses bit-exact offline emulator if COM6 is unplugged)
python model/quickdraw_canvas_train.py

# CLI 8-epoch scratch training on Basys 3 (COM6 @ 3 MBaud) or offline emulator (--simulate)
python model/fpga_train_from_scratch.py --simulate --epochs 8 --samples-per-class 200
```
