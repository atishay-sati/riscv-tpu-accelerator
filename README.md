# RISC-V TPU Accelerator

![Neural Network Accelerator Architecture](images/Neural_Network_Accelerator_Architecture_Infographic.png)

A custom **RV32I RISC-V SoC + INT8 Neural Network Accelerator** with **on-chip hardware backpropagation**, implemented in SystemVerilog on a **Digilent Basys 3 FPGA** (`xc7a35tcpg236-1`, Artix-7 XC7A35T) running at **144 MHz** (closed on Vivado Default implementation strategy).

The system runs and trains a 32-class *Quick, Draw!* MLP ($784 \rightarrow 128 \rightarrow 32$, 104,448 INT8 weights, 160 INT32 biases) entirely on-chip—supporting dense/sparse inference, live single-sketch fine-tuning, and full from-scratch training over a high-speed UART link.

### Key Highlights

- **End-to-End On-Chip Training:** Trains from random initialization (`0xCC`) to **78.88% peak validation accuracy** on 32-class *Quick, Draw!* in pure INT8 hardware (vs. 85.00% offline FP32/QAT baseline), with zero-drift stability verified across 40+ epoch runs.
- **144 MHz Timing Closure (+44% Clock Scaling):** Upgraded from `100 MHz` to `144 MHz` (`6.944 ns` period) via an MMCM (`D=5, M=36, O=5`) with pipelined DSP48E1 PEs, LUT-based requantization, and UG901 True Dual-Port BRAM inference—cutting 16,000-sample epoch times from **`~50.8 s` to `36–39 s`** and inference latency to **sub-1 ms**.
- **Zero Extra BRAM & DSPs for Training:** Reuses the shared $8 \times 8$ systolic array (`74 / 90` DSP48E1s) across forward, backprop, and outer-product gradient passes, storing error buffers in 160 B of distributed LUTRAM.
- **Custom RV32I Control Plane:** Multicycle RV32I CPU running custom C firmware orchestrates packet decoding, inference, and training through a lightweight MMIO interface (`20` LUTs, `0` DSPs).
- **High-Speed Pipelined Link & Analytics:** 8-byte bitmask sparse compression ($2.61\times$ smaller payloads), 8-slot Ping-Pong FIFO at `3 MBaud` (`0.00%` baud error at `144 MHz`, with exact integer division up to `6`–`12 MBaud`), a bit-exact Python INT8 emulator, and toolbox-free MATLAB telemetry/confusion-matrix analysis.

---

## Table of Contents

- [Quick Start](#quick-start)
- [UART Command Protocol](#uart-command-protocol)
- [System Architecture](#system-architecture)
- [RV32I CPU Architecture & Why It Matters](#rv32i-cpu-architecture--why-it-matters)
- [TPU & On-Chip Training Design Decisions](#tpu--on-chip-training-design-decisions)
- [144 MHz Timing Closure & Architecture Optimizations](#144-mhz-timing-closure--architecture-optimizations)
- [Performance & Training Results](#performance--training-results)
- [MATLAB Telemetry & Confusion Matrix Analysis](#matlab-telemetry--confusion-matrix-analysis)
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

- `tb_uart_tpu_120mhz_system.sv` — End-to-end `144 MHz` MMCM system verification (clock frequency check, inference, and training tests)
- `tb_uart_tpu_system.sv` — Baseline multi-image `0xAA` UART $\rightarrow$ CPU $\rightarrow$ TPU $\rightarrow$ UART verification
- `tb_uart_tpu_training_system.sv` — End-to-end `0xAA`, `0xBB`, and `0xCC` verification
- `tb_uart_tpu_highspeed_pipeline.sv` — `0xAD` sparse predict, $4\times$ overlapped `0xBD` Ping-Pong burst, and forward zero-tile skipping
- `tb_tpu_train_from_scratch.sv` — Standalone TPU `0xCC` blank-slate multi-class training

### 3. Run Python Trainer & Interactive GUI (`model/`)

```powershell
# Interactive Tkinter GUI (falls back to bit-exact offline emulator if COM port is unplugged)
python model/quickdraw_canvas_train.py

# CLI scratch training on Basys 3 or bit-exact offline emulator (--simulate)
python model/fpga_train_from_scratch.py --simulate --epochs 20 --samples-per-class 500
```

Both the GUI and CLI feature a `ReduceLROnPlateau` scheduler, fixed `25 samples/class` validation splits, and automatic master CSV logging (`training_logs.csv` and `val_predictions.csv`) with Windows file-lock retry/fallback handling.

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

- **Training Parameter Byte:** `param_byte[4:0]` selects `target_class` (`0..31`), and `param_byte[7:5]` selects `lr_preset` (`0..7`, mapping to right-shift learning rates from `sh 10/11` down to `sh 17/18`, automatically scaling L2 decay and pixel-shift augmentation).
- **Serial Format:** `8N1`, `3,000,000` baud (`48` clks/bit, `0.00%` error at `144 MHz`). Because `144 MHz` is an exact integer multiple of standard high-speed baud rates, the single-clock SoC also supports `6,000,000` baud (`24` clks/bit, `0.00%` error) with zero asynchronous CDC FIFOs.

---

## System Architecture

```text
                       +-----------------------------------------------------------+
                       |          Basys 3 FPGA (144 MHz Single-Clock MMCM)         |
                       |                                                           |
+-----------+  3 MBaud |  +---------------------+     +-------------------------+  |
|  Host PC  | <======> |  | UART RX / TX &      |     |    Custom RV32I CPU     |  |
|  Python   |   UART   |  | 8-Byte Sparse       | --> |  (Multicycle Datapath,  |  |
|  GUI/CLI  |  (0% err)|  | Decompressor + FIFO |     |   Control, UG901 TDP    |  |
+-----------+          |  +---------------------+     |   BRAM + program.mem)   |  |
      |                |                              +------------+------------+  |
      v                |                                           | MMIO Bus      |
+-----------+          |                                           v               |
|  MATLAB   |          |                              +-------------------------+  |
| Telemetry |          |                              |  tpu_mmio (20 LUTs)     |  |
| & ConfMat |          |                              +------------+------------+  |
+-----------+          |                                           |               |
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
| `rtl/uart_tpu_system.sv` | Top-level integration: 144 MHz MMCM, UART, 8-slot Ping-Pong FIFO, RV32I CPU, and TPU |
| `rtl/rv32i_cpu.sv` | Custom multicycle RV32I processor (control unit, pipelined datapath, TDP BRAM data memory) |
| `rtl/data_memory.sv` | UG901-compliant True Dual-Port BRAM (Port A: CPU 32-bit R/W, Port B: UART byte write) |
| `rtl/tpu_mmio.sv` | Memory-mapped TPU control, status, training config, and packet registers |
| `rtl/uart_tpu_controller.sv` | UART packet parser and 8-byte bitmask sparse decompressor |
| `rtl/tpu_top.sv` | Top-level TPU: banked weight BRAMs, activation/score buffers, layer/training muxing |
| `rtl/tpu_training_controller.sv` | 144 MHz pipelined backpropagation, Softmax+CE, zero-drift LFSR rounding & LR-coupled L2 decay |
| `rtl/dense_layer_controller.sv` | Tiled dense-layer controller with forward zero-tile skipping and multiplier-free addressing |
| `rtl/dense_tile_controller.sv` | Coordinates $8 \times 8$ systolic tiles and outer-product gradient mode |
| `rtl/systolic_array_8x8.sv` | $8 \times 8$ parallel MAC array (64 PEs) with selectable signed/unsigned operands |
| `rtl/systolic_pe.sv` | Pipelined DSP48E1 systolic processing element (`AREG/BREG` + `MREG`) |
| `rtl/requantize_int8.sv` | LUT-optimized fixed-point 32-bit accumulator to INT8 requantizer |

---

## RV32I CPU Architecture & Why It Matters

Rather than wiring the UART receiver directly into a hardcoded accelerator state machine, the system places a **custom multicycle RV32I RISC-V processor** (`rv32i_cpu.sv`) in charge of the entire control plane.

### Processor Microarchitecture

The softcore implements the base **RV32I** integer instruction set using a compact multicycle architecture tailored to maximize remaining FPGA resources for the TPU:

- **Control Unit (`control_unit`, `50` LUTs / `3` FFs):** A minimal multicycle FSM sequences Fetch, Decode, Execute, Memory, and Writeback stages without the area overhead of hazard-detection or forwarding networks.
- **Datapath (`cpu_datapath`):** Contains the 32-entry register file, ALU, immediate generator, and registered PC-target logic—using **0 DSP48E1 slices**.
- **On-Chip Memories (`data_memory` + `program.mem`):** Uses True Dual-Port Block RAM for data memory (eliminating LUTRAM congestion) and Block RAM for instruction memory compiled via `riscv64-unknown-elf-gcc`.
- **Memory-Mapped TPU Interface (`tpu_mmio.sv`, `20` LUTs / `27` FFs):** Exposes the TPU as memory-mapped registers so standard RV32I load/store instructions (`lw` / `sw`) configure `target_class`, `lr_preset`, `round_mode`, `l2_enable`, trigger `0xCC` weight wipes, launch forward/backward passes, poll `busy`/`done` status, and read back predicted classes.

### Why Having a Custom CPU Is Important

1. **Clean Control-Plane vs. Data-Plane Separation:** Matrix multiplication and backpropagation belong in dedicated systolic hardware, whereas command parsing, `lr_preset` lookup tables, Ping-Pong buffer management, and sequencing (`0xAA`/`0xAD` inference vs. `0xBB` train-and-reinfer vs. `0xAB`/`0xBD` single-forward bulk training) belong in C firmware.
2. **Firmware Agility Without Re-Synthesizing the FPGA:** Modifying the UART protocol, tuning learning-rate shift mappings, or adding multi-step training routines only requires recompiling C firmware with `./build_mem.sh` (a few seconds) instead of redesigning Verilog FSMs and waiting on full Vivado synthesis and place-and-route.
3. **Minimal Silicon Tax:** Excluding `tpu_top`, the entire CPU, memories, and MMIO wrapper consume only **~12% of the Artix-7 LUTs**, **2 BRAM tiles**, and **0 DSPs**—preserving **39 BRAM tiles** and **all 74 DSP48E1s** for the neural network accelerator.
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

### 3. Zero-BRAM, Zero-Drift Hardware Backpropagation

Fitting stable, multi-dozen-epoch INT8 training inside an Artix-7 XC7A35T required eliminating both extra BRAMs and systematic quantization bias:

- **Distributed Error Buffers:** `output_error_buffer` (32 B) and `hidden_error_buffer` (128 B) map to distributed LUTRAM (`0` extra BRAM tiles).
- **Hardware Softmax + Cross-Entropy:** Uses a 32-entry integer exponential LUT and a 22-bit restoring divider to compute $\delta_o = \hat{p} - y$ on-chip without floating-point units.
- **Zero-Drift Stochastic Rounding & LR-Coupled L2 Decay:** A 24-bit maximal-length LFSR ($x^{24} + x^{23} + x^{22} + x^{17} + 1$, period $16{,}777{,}215$, covering all 104,448 weights $>160\times$ without repetition) drives mathematically unbiased stochastic rounding on both weights and biases, plus LR-scaled L2 weight decay. Fixing asymmetric odd-delta bias rounding and uncoupled L2 decay completely eliminated late-epoch ReLU neuron death across 40+ epoch training runs.
- **DSP-Free Addressing & Zero-Tile Sparsity:** Hidden-layer base addresses use a running accumulator / shift-and-add (zero DSPs), and zero-tile skipping bypasses systolic tiles whenever an 8-element activation or error block is all zeros.

### 4. Sparse Bitmask Compression & 8-Slot Ping-Pong FIFO

Because *Quick, Draw!* sketches are mostly background zeros, the host packs every 8 pixels into a 1-byte bitmask followed by only the non-zero pixel bytes—cutting average payload size from **784 B to 301 B** ($2.61\times$ compression). Pairing this with an 8-slot Ping-Pong FIFO lets the host stream the next sketch while the FPGA computes the current forward and backward pass.

---

## 144 MHz Timing Closure & Architecture Optimizations

To push the entire single-clock SoC from **100 MHz (`10.000 ns`)** to **144 MHz (`6.944 ns`)** using Vivado's Default implementation strategy without losing bit-exact INT8 math, six critical paths were refactored:

1. **DSP48E1 Internal Pipelining (`systolic_pe.sv`):** Enabled internal `AREG/BREG` and `MREG` pipeline stages inside each PE's DSP slice, recovering `~2.9 ns` of setup slack.
2. **LUT-Based Requantizer (`requantize_int8.sv`):** Replaced a deep 64-bit carry chain with LUT-based logic, saving `~11 ns` of combinational delay.
3. **UG901 True Dual-Port BRAM Refactor (`data_memory.sv`):** Rewrote `data_memory` into Vivado's canonical TDP BRAM template with separate `always @(posedge clk)` blocks and pre-decoded byte-lane enables, resolving `[Synth 8-2913]` and eliminating LUTRAM routing congestion.
4. **Multiplier-Free Tile Addressing (`dense_layer_controller.sv`):** Replaced a combinational DSP multiplier with a running weight-base accumulator (`neuron_group_weight_base`) and pre-registered loop bounds.
5. **Backprop Critical-Path Splitting (`tpu_training_controller.sv`):** Pipelined the unbuffered bias BRAM read, split 33-bit bias subtraction and clamping across states, and decoupled high-fanout (`442` loads) tile zero-checks into dedicated `ST_C_TILE_CHECK` / `ST_D_TILE_CHECK` states.
6. **Registered CPU PC Targets (`cpu_datapath.sv`):** Replaced combinational decoder paths in branch/jump target calculations with already-registered pipeline signals (`imm_q`, `jump_type_q`, `branch_type_q`).

---

## Performance & Training Results

### Inference & Link Benchmarks (`100 MHz` vs. `144 MHz`)

| Metric | `100 MHz` Baseline | `144 MHz` Current |
| :--- | :---: | :---: |
| System Clock Period | `10.000 ns` | **`6.944 ns` (+44% freq)** |
| FPGA Hardware Inference Latency | `1.346 ms` (`134,629` cycles) | **Sub-1 ms (`~0.95 ms`)** |
| Training Epoch Runtime (`16,000` samples/epoch) | `~46–50.8 s` | **`36–39 s` (-25% to -30%)** |
| Blank-Slate Weight Wipe (`0xCC`, 104,448 weights) | `15.4 ms` | **`~10.7 ms`** |
| Sparse UART Payload (`0xAD` / `0xBD`) | `301 B` avg ($2.61\times$ compression) | `301 B` avg (`3 MBaud`, `0.00%` error) |
| CPU Reference (Intel Core Ultra 9, TFLite INT8) | `0.148 ms` | `0.148 ms` |

### On-Chip Training From Scratch (32-Class *Quick, Draw!*)

Measured on Basys 3 hardware (`500` sketches/class/epoch = `16,000` samples/epoch, `800` validation sketches, $\pm 1\text{ px}$ shift augmentation, `ReduceLROnPlateau` LR schedule, LR-coupled hardware L2 decay, zero-drift stochastic rounding):

- **Pre-trained Offline FP32/QAT Baseline:** `85.00%` Val Acc
- **After `0xCC` Wipe (Epoch 0):** `~1.88%` Val Acc (chance $\approx 3.1\%$)
- **Peak On-Chip Validation Accuracy (`144 MHz`, Zero-Drift RTL):** **`78.88%`**
- **Long-Run Stability:** Verified across **40+ epochs** with flat, stable epoch runtimes (`36–39 s/epoch`) and zero late-epoch accuracy collapse or ReLU neuron death.

<details>
<summary><strong>Reference 12-Epoch Progression (100 MHz Baseline Run — 75.88% Peak)</strong></summary>

| Epoch | LR Preset | Val Accuracy | Online Accuracy | Epoch Time (`100 MHz`) |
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

</details>

---

## MATLAB Telemetry & Confusion Matrix Analysis

The `matlab/` directory provides a 100% base-MATLAB analysis suite (no Statistics or Deep Learning Toolbox required) that ingests the master CSV logs appended by the Python trainer:

- `matlab/analyze_tpu_fpga.m` — Plots multi-run accuracy curves, learning-rate transitions, and epoch runtime stability from `training_logs.csv` to diagnose quantization drift and schedule bottlenecks.
- `matlab/plot_confusion.m` — Builds and renders 32-class normalized confusion matrices from `val_predictions.csv` using base `accumarray` and `imagesc`, exporting publication-ready figures directly into `images/`.

---

## FPGA Resource Utilization

Post-implementation utilization on the **Digilent Basys 3 (`xc7a35tcpg236-1`)** (verified `100 MHz` baseline release build without ILA; the `144 MHz` build adds 1 `MMCME2_ADV`, minor pipeline FFs, and migrates `data_memory` from LUTRAM to UG901 True Dual-Port BRAM while keeping DSP usage identical at `74 / 90`).

### Total System Utilization (`uart_tpu_system` — Baseline Build)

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

- **Board / FPGA:** Digilent Basys 3 — AMD/Xilinx Artix-7 XC7A35T (`xc7a35tcpg236-1`) @ `144 MHz`
- **Toolchain:** Vivado 2026.1, SystemVerilog, `riscv64-unknown-elf-gcc` (RV32I), Python 3, MATLAB
- **Configuration:** Supports JTAG programming and onboard SPIx4 configuration flash (`tpu_config.mcs`)

```text
riscv-tpu-accelerator/
├── constraints/          # basys3.xdc pinout and clock constraints
├── firmware/             # RV32I C/assembly firmware & build_mem.sh
├── images/               # Architecture diagrams & MATLAB-exported telemetry plots
├── matlab/               # Toolbox-free training telemetry & confusion-matrix scripts
├── mem_files/            # Quantized INT8 weights, biases, multipliers, shifts
├── model/
│   ├── quickdraw_canvas_train.py   # Interactive GUI (predict, 0xBB fine-tune, 0xBD scratch train)
│   ├── fpga_train_from_scratch.py  # High-speed CLI scratch trainer & ReduceLROnPlateau schedules
│   ├── tpu_uart_link.py            # UART transport, Ping-Pong windowing, bit-exact INT8 emulator
│   └── quickdraw_dense_32_int8.tflite
├── rtl/                  # RV32I CPU, UG901 TDP BRAM, MMIO, UART controller, TPU & backprop engine
├── sim/                  # SystemVerilog testbenches (including 144 MHz MMCM system verification)
├── .gitattributes        # Linguist override for MATLAB (.m) scripts
└── README.md
```

---

## Future Work

With Stage 0 (`144 MHz` single-clock timing closure) complete, the next architectural milestones target **< 5 s/epoch** ($>10\times$ total speedup over the original `100 MHz` baseline):

- **Stage 1 — 8-Bank Parallel RMW Weight Updates & Streaming Reads:** Replace the serialized 1-bank-at-a-time `ST_RMW_P0..P3` loop with 8 parallel 17-bit RMW pipelines (`0` extra DSPs) and autonomous streaming BRAM reads to drop epoch time from `36–39 s` to `~14–18 s`.
- **Stage 2 — $B=8$ Mini-Batching & Double-Buffered PE Weights:** Amortize weight loads and updates across 8 sketches per gradient step while overlapping tile loads with systolic compute.
- **Stage 3 — `6 MBaud` Link & South-Edge VPU:** Step UART up to `6 MBaud` (`24` clks/bit, `0.00%` error at `144 MHz`) and stream requantization/ReLU directly off the south edge of the systolic array.
- **Programmable Layer Descriptors:** Generalize the MMIO interface to support configurable layer dimensions, multi-layer MLPs, and convolution/pooling kernels.
