# RISC-V TPU Accelerator

![Neural Network Accelerator Architecture](images/Neural_Network_Accelerator_Architecture_Infographic.png)

A custom **RV32I RISC-V SoC + INT8 Neural Network Accelerator** with **on-chip hardware backpropagation**, implemented in SystemVerilog on a **Digilent Basys 3 FPGA** (`xc7a35tcpg236-1`, Artix-7 XC7A35T) at **100 MHz**.

The system runs and trains a 32-class *Quick, Draw!* MLP ($784 \rightarrow 128 \rightarrow 32$, 104,448 INT8 weights, 160 INT32 biases) entirely on-chip—supporting dense/sparse inference, live single-sketch fine-tuning, and full from-scratch training over a high-speed UART link.

### Key Highlights

- **End-to-End On-Chip Training:** Trains from random initialization (`0xCC`) to **77.25% peak validation accuracy** on 32-class *Quick, Draw!* in pure INT8 hardware (vs. 85.00% offline FP32/QAT baseline).
- **Zero Extra BRAM & DSPs for Training:** Reuses the shared $8 \times 8$ systolic array (`74 / 90` DSP48E1s) and stores error buffers in 160 B of distributed LUTRAM (`41 / 50` BRAM tiles total).
- **Custom RV32I Control Plane:** Multicycle RV32I CPU orchestrates packet decoding, inference, and training through a lightweight MMIO interface (`20` LUTs, `0` DSPs).
- **High-Speed Pipelined Link:** 8-byte bitmask sparse compression ($2.61\times$ smaller payloads) + 8-slot Ping-Pong FIFO at 2–3 MBaud.

---

## Table of Contents

- [Quick Start](#quick-start)
- [UART Command Protocol](#uart-command-protocol)
- [System Architecture](#system-architecture)
- [RV32I CPU Architecture & Why It Matters](#rv32i-cpu-architecture--why-it-matters)
- [TPU & On-Chip Training Design Decisions](#tpu--on-chip-training-design-decisions)
- [Performance & Training Results](#performance--training-results)
- [FPGA Resource Utilization](#fpga-resource-utilization)
- [Platform & Repository Structure](#platform--repository-structure)
- [Future Work](#future-work)

---

## Quick Start

### 1. Build RV32I Firmware (WSL2 Ubuntu)

```bash
cd firmware
./build_mem.sh
```

Compiles the control firmware using `riscv64-unknown-elf-gcc -march=rv32i -mabi=ilp32` and outputs `programs/program.mem`.

### 2. Run Vivado Simulation

Key testbenches in `sim/`:

- `tb_uart_tpu_system.sv` — Baseline multi-image `0xAA` UART $\rightarrow$ CPU $\rightarrow$ TPU $\rightarrow$ UART verification
- `tb_uart_tpu_training_system.sv` — End-to-end `0xAA`, `0xBB`, and `0xCC` verification
- `tb_uart_tpu_highspeed_pipeline.sv` — `0xAD` sparse predict, $4\times$ overlapped `0xBD` Ping-Pong burst, and forward zero-tile skipping
- `tb_tpu_train_from_scratch.sv` — Standalone TPU `0xCC` blank-slate multi-class training

### 3. Run Python Trainer & Interactive GUI (`model/`)

```powershell
# Interactive Tkinter GUI (falls back to bit-exact offline emulator if COM6 is unplugged)
python model/quickdraw_canvas_train.py

# CLI scratch training on Basys 3 (COM6) or offline emulator (--simulate)
python model/fpga_train_from_scratch.py --simulate --epochs 8 --samples-per-class 200
```

---

## UART Command Protocol

| Header | Payload | Mode |
| :--- | :--- | :--- |
| `0xAA` | `784` raw pixel bytes | Dense INT8 inference |
| `0xAD` | `98` bitmask blocks (`[mask, nonzeros...]`) | Sparse INT8 inference |
| `0xBB` | `param_byte` + `784` raw bytes | Interactive train step + re-infer |
| `0xAB` | `param_byte` + `784` raw bytes | Fast bulk train (single-forward + L2) |
| `0xBD` | `param_byte` + `98` bitmask blocks | Sparse fast bulk train (single-forward + L2) |
| `0xCC` | *(1 byte)* | Blank-slate random weight `[-15..+15]` & zero-bias init |

- **Training Parameter Byte:** `param_byte[4:0]` selects `target_class` (`0..31`), and `param_byte[7:5]` selects `lr_preset` (`0..7`, mapping to right-shift learning rates from `sh 10/11` down to `sh 17/18`).
- **Serial Format:** `8N1`, `2,000,000` baud default in GUI (supports `921,600` legacy and up to `3,000,000` baud CLI).

---

## System Architecture

```text
                       +-----------------------------------------------------------+
                       |                Basys 3 FPGA (100 MHz)                     |
                       |                                                           |
+-----------+  2-3 MBd |  +---------------------+     +-------------------------+  |
|  Host PC  | <======> |  | UART RX / TX &      |     |    Custom RV32I CPU     |  |
|  Python   |   UART   |  | 8-Byte Sparse       | --> |  (Multicycle Datapath,  |  |
|  GUI/CLI  |          |  | Decompressor + FIFO |     |   Control, Inst/Data    |  |
+-----------+          |  +---------------------+     |   Memory: program.mem)  |  |
                       |                              +------------+------------+  |
                       |                                           | MMIO Bus      |
                       |                                           v               |
                       |                              +-------------------------+  |
                       |                              |  tpu_mmio (20 LUTs)     |  |
                       |                              +------------+------------+  |
                       |                                           |               |
                       |                              +------------v------------+  |
                       |                              |    TPU Accelerator      |  |
                       |                              |  - 8x8 Systolic Array   |  |
                       |                              |  - 8-Bank Weight BRAMs  |  |
                       |                              |  - Hardware Backprop    |  |
                       |                              +-------------------------+  |
                       +-----------------------------------------------------------+
```

### Core RTL Modules

| Module | Purpose |
| :--- | :--- |
| `rtl/uart_tpu_system.sv` | Top-level integration: UART, 8-slot Ping-Pong FIFO, RV32I CPU, and TPU |
| `rtl/rv32i_cpu.sv` | Custom multicycle RV32I processor (control unit, datapath, data memory) |
| `rtl/tpu_mmio.sv` | Memory-mapped TPU control, status, training config, and packet registers |
| `rtl/uart_tpu_controller.sv` | UART packet parser and 8-byte bitmask sparse decompressor |
| `rtl/tpu_top.sv` | Top-level TPU: banked weight BRAMs, activation/score buffers, layer/training muxing |
| `rtl/tpu_training_controller.sv` | 100 MHz pipelined backpropagation, Softmax+CE, LFSR stochastic rounding & L2 decay |
| `rtl/dense_layer_controller.sv` | Tiled dense-layer controller with forward zero-tile skipping |
| `rtl/dense_tile_controller.sv` | Coordinates $8 \times 8$ systolic tiles and outer-product gradient mode |
| `rtl/systolic_array_8x8.sv` | $8 \times 8$ parallel MAC array (64 PEs) with selectable signed/unsigned operands |
| `rtl/systolic_pe.sv` | Individual systolic processing element |
| `rtl/requantize_int8.sv` | Fixed-point 32-bit accumulator to INT8 requantizer |

---

## RV32I CPU Architecture & Why It Matters

Rather than wiring the UART receiver directly into a hardcoded accelerator state machine, the system places a **custom multicycle RV32I RISC-V processor** (`rv32i_cpu.sv`) in charge of the entire control plane.

### Processor Microarchitecture

The softcore implements the base **RV32I** integer instruction set using a compact multicycle architecture tailored to maximize remaining FPGA resources for the TPU:

- **Control Unit (`control_unit`, `50` LUTs / `3` FFs):** A minimal multicycle FSM sequences Fetch, Decode, Execute, Memory, and Writeback stages without the area overhead of hazard-detection or forwarding networks.
- **Datapath (`cpu_datapath`, `1,548` LUTs / `1,123` FFs):** Contains the 32-entry register file, ALU, immediate generator, and PC logic—using **0 DSP48E1 slices**.
- **On-Chip Memories (`data_memory` + `program.mem`):** Uses `2` BRAM tiles total (`1` for data memory alongside `768` LUTRAM elements, and `1` for instruction memory compiled via `riscv64-unknown-elf-gcc`).
- **Memory-Mapped TPU Interface (`tpu_mmio.sv`, `20` LUTs / `27` FFs):** Exposes the TPU as memory-mapped registers so standard RV32I load/store instructions (`lw` / `sw`) configure `target_class`, `lr_preset`, `round_mode`, `l2_enable`, trigger `0xCC` weight wipes, launch forward/backward passes, poll `busy`/`done` status, and read back predicted classes.

### Why Having a Custom CPU Is Important

1. **Clean Control-Plane vs. Data-Plane Separation:** Matrix multiplication and backpropagation belong in dedicated systolic hardware, whereas command parsing, `lr_preset` lookup tables, Ping-Pong buffer management, and sequencing (`0xAA`/`0xAD` inference vs. `0xBB` train-and-reinfer vs. `0xAB`/`0xBD` single-forward bulk training) belong in software. Offloading control flow to the RV32I core keeps the TPU RTL clean and deterministic.
2. **Firmware Agility Without Re-Synthesizing the FPGA:** Modifying the UART protocol, tuning learning-rate shift mappings, or adding multi-step training routines only requires recompiling C firmware with `./build_mem.sh` (a few seconds) instead of redesigning Verilog FSMs and waiting on full Vivado synthesis and place-and-route.
3. **Minimal Silicon Tax:** Excluding `tpu_top`, the entire CPU, memories, and MMIO wrapper consume only **~2,581 LUTs (~12.4% of the Artix-7)**, **2 BRAM tiles**, and **0 DSPs**. That preserves **39 BRAM tiles** and **all 74 DSP48E1s** for the neural network accelerator.
4. **True SoC Foundation:** Integrating a general-purpose RISC-V processor with a memory-mapped TPU mirrors real-world edge AI SoCs—allowing the FPGA to evolve toward autonomous, host-free execution and programmable multi-layer workloads.

---

## TPU & On-Chip Training Design Decisions

### 1. Shared $8 \times 8$ Systolic Array (Forward & Backward Reuse)

A single $8 \times 8$ systolic array (`64` PEs) is time-multiplexed across four distinct operations:

- **Forward pass:** Hidden ($784 \rightarrow 128$) and output ($128 \rightarrow 32$) dense matrix-vector tiles.
- **Error backpropagation:** Transposed matrix multiplication ($W_o^T \delta_o$) using signed operand mode.
- **Gradient computation:** Outer-product mode ($\delta \cdot a^T$) to produce 64 weight gradients per tile.

This keeps total DSP usage flat at **74 / 90 DSP48E1s** even after adding full hardware backpropagation.

### 2. Eight-Bank Parallel Weight Memory

Each layer's weights are striped across eight independent simple dual-port BRAM banks so all eight rows of a systolic tile load in parallel. For neuron $n$ and input feature $f$ (with $F$ input features):

$$\text{bank}(n) = n \bmod 8, \qquad \text{addr}(n, f) = \left\lfloor \frac{n}{8} \right\rfloor F + f$$

| Tile-Loading Operation | Sequential Approach | 8-Bank Parallel Approach |
| :--- | :---: | :---: |
| Weight memory reads (per $8 \times 8$ tile) | 64 | 8 |
| Weight-loading cycles (3 cycles/read) | 192 | 24 |
| Activation-loading cycles | 24 | 24 |
| **Total tile-loading cycles** | **216** | **48 ($4.5\times$ reduction)** |

### 3. Zero-BRAM, 100 MHz Pipelined Backpropagation

Fitting full training inside an Artix-7 XC7A35T at 100 MHz required eliminating extra BRAMs and DSPs while keeping combinational paths $\le 5$ logic levels per stage:

- **Distributed Error Buffers:** `output_error_buffer` (32 B) and `hidden_error_buffer` (128 B) map to distributed LUTRAM (`0` extra BRAM tiles).
- **Hardware Softmax + Cross-Entropy:** Uses a 32-entry integer exponential LUT and a 22-bit restoring divider to compute $\delta_o = \hat{p} - y$ on-chip without floating-point units.
- **Pipelined Update Datapaths:**
  - *Weight update:* 4-stage 17-bit pipeline (`MUX -> ABS/MASK -> SHIFT/CMP -> ADD/CLAMP/WRITE`) shared across both layers.
  - *Hidden error:* 3-stage rounder/shifter/clamper overlapped with activation read wait states (`0` extra latency cycles).
  - *Bias update:* 2-stage INT32 saturating updater overlapped with bias read wait states.
- **24-Bit Maximal-Length LFSR:** Polynomial $x^{24} + x^{23} + x^{22} + x^{17} + 1$ (period $16{,}777{,}215$, covering all 104,448 weights $>160\times$ without repetition) drives stochastic rounding, calibrated stochastic L2 weight decay, and decorrelated zero-mean `0xCC` random weight initialization (`[-15..+15]`).
- **DSP-Free Addressing & Sparsity:** Hidden-layer base addresses use shift-and-add ($hg \times 784 = hg \cdot (512 + 256 + 16)$ with `(* use_dsp = "no" *)`), and zero-tile skipping bypasses systolic tiles whenever an 8-element activation or error block is all zeros.

### 4. Sparse Bitmask Compression & 8-Slot Ping-Pong FIFO

Because *Quick, Draw!* sketches are mostly background zeros, the host packs every 8 pixels into a 1-byte bitmask followed by only the non-zero pixel bytes—cutting average payload size from **784 B to 301 B** ($2.61\times$ compression). Pairing this with an 8-slot Ping-Pong FIFO lets the host stream the next sketch while the FPGA computes the current forward and backward pass.

---

## Performance & Training Results

### Inference & Link Benchmarks

| Metric | Result |
| :--- | :--- |
| FPGA hardware inference (`100 MHz`) | **1.346 ms** (`134,629` cycles) |
| CPU baseline (Intel Core Ultra 9, TFLite INT8) | **0.148 ms** |
| Sparse UART payload (`0xAD` / `0xBD`) | **301 B** avg vs. `784 B` raw ($2.61\times$ smaller) |
| Blank-slate weight wipe (`0xCC`, 104,448 weights + 160 biases) | **15.4 ms** |

### On-Chip Training From Scratch (32-Class *Quick, Draw!*)

Measured on Basys 3 hardware (`500` fresh sketches/class/epoch = `16,000` samples/epoch, `800` validation sketches, $\pm 1\text{ px}$ shift augmentation, monotonic LR schedule, hardware L2 enabled):

- **Pre-trained Offline FP32/QAT Baseline:** `85.00%` Val Acc
- **After `0xCC` Wipe (Epoch 0):** `1.88%` Val Acc (chance $\approx 3.1\%$)
- **Peak Validation Accuracy (Epoch 11):** **`75.88%`** (`76.0%` online)
- **Final Validation Accuracy (Epoch 12):** **`74.12%`** (`76.4%` online)
- **Total 12-Epoch Runtime:** **`602.7 s`** (`~46–49 s/epoch`, $\approx 3.0\text{ ms/sketch}$)

| Epoch | LR Preset | Val Accuracy | Online Accuracy | Epoch Time |
| :---: | :--- | :---: | :---: | :---: |
| 0 | *(0xCC Wipe)* | 1.88% | — | 15.4 ms |
| 1 | `LR=1` (`sh 10/11`) | 51.50% | 41.0% | 51.0 s |
| 2 | `LR=1` (`sh 10/11`) | 51.75% | 50.3% | 43.0 s |
| 3 | `LR=2` (`sh 11/12`) | 65.50% | 59.4% | 44.6 s |
| 6 | `LR=0` (`sh 12/13`) | 70.62% | 68.6% | 46.3 s |
| 8 | `LR=3` (`sh 13/14`) | 72.50% | 71.4% | 48.0 s |
| 10 | `LR=4` (`sh 14/15`) | 74.50% | 73.1% | 49.4 s |
| 11 | `LR=5` (`sh 15/16`) | **75.88%** | 76.0% | 48.8 s |
| 12 | `LR=5` (`sh 15/16`) | 74.12% | **76.4%** | 49.5 s |

---

## FPGA Resource Utilization

Post-implementation utilization on the **Digilent Basys 3 (`xc7a35tcpg236-1`)** at **100 MHz** (timing closed, `10.0 ns` clock period, release build without ILA).

### Total System Utilization (`uart_tpu_system`)

| Resource | Used | Available | Utilization |
| :--- | :---: | :---: | :---: |
| Slice LUTs | 11,548 | 20,800 | 55.5% |
| — LUT as Logic | 10,542 | 20,800 | 50.7% |
| — LUT as Memory | 1,006 | 9,600 | 10.5% |
| Slice Registers | 8,489 | 41,600 | 20.4% |
| F7 Muxes | 914 | 16,300 | 5.6% |
| F8 Muxes | 222 | 8,150 | 2.7% |
| Slices | 4,517 | 8,150 | 55.4% |
| Block RAM Tiles | 41 | 50 | 82.0% |
| DSPs (`DSP48E1`) | 74 | 90 | 82.2% |
| Bonded IOB | 13 | 106 | 12.3% |
| BUFGCTRL | 1 | 32 | 3.1% |

### Hierarchical Utilization by Module

| Module | Slice LUTs | Slice Regs | F7 Muxes | F8 Muxes | Slices | LUT Logic | LUT Mem | BRAM Tiles | DSPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uart_tpu_system` (total)** | **11,548** | **8,489** | **914** | **222** | **4,517** | **10,542** | **1,006** | **41** | **74** |
| ├─ `uart_transmitter` (`uart_tx`) | 19 | 18 | 0 | 0 | 9 | 19 | 0 | 0 | 0 |
| ├─ `uart_receiver` (`uart_rx`) | 38 | 31 | 0 | 0 | 15 | 38 | 0 | 0 | 0 |
| ├─ `packet_controller` (`uart_tpu_controller`) | 176 | 88 | 0 | 0 | 85 | 176 | 0 | 0 | 0 |
| └─ **`cpu` (`rv32i_cpu`)** | **10,847** | **8,207** | **900** | **222** | **4,407** | **9,841** | **1,006** | **41** | **74** |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `tpu_interface` (`tpu_mmio`) | 20 | 27 | 0 | 0 | 24 | 20 | 0 | 0 | 0 |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `tpu_accelerator` (`tpu_top`) | 8,266 | 6,959 | 575 | 154 | 3,457 | 8,028 | 238 | 39 | 74 |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `datapath` (`cpu_datapath`) | 1,548 | 1,123 | 276 | 68 | 752 | 1,548 | 0 | 0 | 0 |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `data_mem` (`data_memory`) | 958 | 22 | 49 | 0 | 270 | 190 | 768 | 1 | 0 |
| &nbsp;&nbsp;&nbsp;&nbsp;└─ `controller` (`control_unit`) | 50 | 3 | 0 | 0 | 26 | 50 | 0 | 0 | 0 |

> [!NOTE]
> Parent rows (`uart_tpu_system`, `cpu`) include their child submodules. Inside `cpu`, the 41 BRAM tiles break down into 39 for `tpu_top`, 1 for `data_memory`, and 1 for instruction memory (`program.mem`).

---

## Platform & Repository Structure

- **Board / FPGA:** Digilent Basys 3 — AMD/Xilinx Artix-7 XC7A35T (`xc7a35tcpg236-1`) @ `100 MHz`
- **Toolchain:** Vivado 2026.1, SystemVerilog, `riscv64-unknown-elf-gcc` (RV32I), Python 3
- **Configuration:** Supports JTAG programming and onboard SPIx4 configuration flash (`tpu_config.mcs`)

```text
riscv-tpu-accelerator/
├── constraints/          # basys3.xdc pinout and 100 MHz clock constraints
├── firmware/             # RV32I C/assembly firmware & build_mem.sh
├── images/               # Architecture diagrams
├── mem_files/            # Quantized INT8 weights, biases, multipliers, shifts
├── model/
│   ├── quickdraw_canvas_train.py   # Interactive GUI (predict, 0xBB fine-tune, 0xBD scratch train)
│   ├── fpga_train_from_scratch.py  # High-speed CLI scratch trainer & LR schedules
│   ├── tpu_uart_link.py            # UART transport, Ping-Pong windowing, bit-exact emulator
│   └── quickdraw_dense_32_int8.tflite
├── rtl/                  # RV32I CPU, MMIO, UART controller, TPU & training controller
├── sim/                  # SystemVerilog testbenches
└── README.md
```

---

## Future Work

- **Pipelined RMW Weight Updates:** Stream `ST_RMW_P0_MUX..P3_WRITE` with a 4-stage valid shift register (or parallelize writes across all 8 weight banks) to push training compute below the $\approx 24\text{ s/epoch}$ UART wire floor.
- **Programmable Layer Descriptors:** Generalize the MMIO interface to support configurable layer dimensions, multi-layer MLPs, and convolution/pooling kernels.
