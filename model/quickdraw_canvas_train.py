"""
Interactive Quick, Draw! FPGA TPU Application — Inference, Live Fine-Tuning,
and High-Speed Pipelined On-Chip Training From Scratch.

Preserves `quickdraw_canvas_predict.py` untouched while supporting:
  - 0xAA / 0xAD : Dense or 8-byte bitmask-compressed INT8 inference
  - 0xBB        : Interactive single-sketch live fine-tuning (+ re-infer)
  - 0xAB / 0xBD : High-speed Single-Forward pipelined bulk dataset training
                  (2,000,000 baud + 8-slot Ping-Pong Ring Buffer + Sparse Bitmask)
  - 0xCC        : Blank-slate random weight [-15..+15] & zero-bias wipe
  - Master CSV  : Appends every run into `training_logs.csv` and
                  `val_predictions.csv` (separated by a blank row) for MATLAB.
"""

from __future__ import annotations

import csv
from datetime import datetime
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw

try:
    import tensorflow as tf
except Exception:
    tf = None

from fpga_train_from_scratch import (
    augment_shift_batch,
    evaluate_accuracy,
    load_quickdraw_epoch_slice,
    load_quickdraw_subset,
    select_lr_preset,
)
from tpu_uart_link import (
    CLASSES,
    DEFAULT_BAUD_RATE,
    DEFAULT_SERIAL_PORT,
    FPGATPUTransport,
    IMAGE_SIZE,
    LEGACY_BAUD_RATE,
    MID_BAUD_RATE,
    PING_PONG_WINDOW,
    PreventWindowsSleep,
    SimulatedFPGATPU,
    encode_bitmask_sparse,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "quickdraw_dense_32_int8.tflite"
DATA_DIR = BASE_DIR / "quickdraw_data"

TRAINING_LOG_CSV = BASE_DIR / "training_logs.csv"
VAL_PREDICTIONS_CSV = BASE_DIR / "val_predictions.csv"

CANVAS_SIZE = 280
MODEL_SIZE = 28
BRUSH_WIDTH = 10
INVERT_IMAGE = False

FPGA_CLOCK_FREQ_HZ = 100_000_000
FPGA_INFERENCE_CYCLES = 134_629
FPGA_INFERENCE_TIME_MS = (FPGA_INFERENCE_CYCLES / FPGA_CLOCK_FREQ_HZ) * 1000.0

FIXED_VAL_PER_CLASS = 25
DEFAULT_REDUCE_LR_PATIENCE = 4
DEFAULT_CRASH_MAX_DROP = 5.0

# Ordered firmware learning-rate ladder from highest LR to lowest LR
LR_LADDER = [1, 2, 0, 3, 4, 5, 6, 7]
LR_TO_RANK = {lr: idx for idx, lr in enumerate(LR_LADDER)}

LR_PRESET_LABELS = [
    "0: Default Fine-Tune (sh 12/13)",
    "1: Fast Scratch (sh 10/11)",
    "2: Medium Scratch (sh 11/12)",
    "3: Gentle Polish (sh 13/14)",
    "4: Fine Polish (sh 14/15)",
    "5: Ultra-Fine (sh 15/16)",
    "6: Micro-Step (sh 16/17)",
    "7: Final Settle (sh 17/18)",
]


def append_run_to_csv(csv_path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """
    Appends a training/prediction run to a single master CSV file.
    Writes the header only if the file is new/empty, and inserts a blank row
    between consecutive runs for clean visual separation and MATLAB parsing.
    """
    if not rows:
        return
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        if file_exists:
            csv.writer(f).writerow([])
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


class QuickDrawTrainApp:

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Quick, Draw! Basys 3 RISC-V + INT8 TPU — High-Speed On-Chip Training")
        self.root.resizable(False, False)

        self.labels = list(CLASSES)
        self.interpreter = None
        self.frozen_baseline: SimulatedFPGATPU | None = None
        self.input_scale = float(np.float32(1.0 / 255.0))
        self.input_zero_point = -128

        t0 = time.perf_counter()
        if tf is not None and MODEL_PATH.exists():
            try:
                self.interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
                self.interpreter.allocate_tensors()
                self.input_info = self.interpreter.get_input_details()[0]
                self.output_info = self.interpreter.get_output_details()[0]
                self.input_scale, self.input_zero_point = self.input_info["quantization"]
            except Exception:
                self.interpreter = None

        if self.interpreter is None:
            self.frozen_baseline = SimulatedFPGATPU(base_dir=BASE_DIR)

        self.cpu_model_setup_ms = (time.perf_counter() - t0) * 1000.0

        self.tpu_lock = threading.Lock()
        self.tpu: FPGATPUTransport | None = None
        self.training_active = False
        self.stop_requested = False
        self.rng = np.random.default_rng()

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x: int | None = None
        self.last_y: int | None = None

        self._build_ui()
        self._reconnect_transport(initial=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ========================================================
    # UI LAYOUT
    # ========================================================

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, padx=12, pady=10)
        outer.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(outer)
        left_col.pack(side=tk.LEFT, anchor="n", padx=(0, 12))

        tk.Label(
            left_col,
            text="280×280 Sketch Canvas (28×28 INT8 TPU Input)",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        self.canvas = tk.Canvas(
            left_col,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross",
            highlightthickness=1,
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        canvas_btns = tk.Frame(left_col)
        canvas_btns.pack(fill=tk.X, pady=6)

        self.btn_predict = tk.Button(
            canvas_btns, text="Predict", width=12, command=self.predict_drawing
        )
        self.btn_predict.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_sample = tk.Button(
            canvas_btns, text="Load Sample", width=12, command=self.load_random_class_sample
        )
        self.btn_sample.pack(side=tk.LEFT, padx=4)

        self.btn_clear = tk.Button(
            canvas_btns, text="Clear", width=8, command=self.clear
        )
        self.btn_clear.pack(side=tk.LEFT, padx=(4, 0))

        ft_frame = tk.LabelFrame(
            left_col, text="Live Sketch Fine-Tuning (0xBB)", padx=8, pady=8
        )
        ft_frame.pack(fill=tk.X, pady=(4, 0))

        tk.Label(ft_frame, text="Target Label:").grid(row=0, column=0, sticky="w")
        class_choices = [f"{i:2d}: {name}" for i, name in enumerate(self.labels)]
        self.target_combo = ttk.Combobox(
            ft_frame, values=class_choices, state="readonly", width=22
        )
        self.target_combo.current(13)
        self.target_combo.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=2)

        tk.Label(ft_frame, text="LR Preset:").grid(row=1, column=0, sticky="w")
        self.lr_combo = ttk.Combobox(
            ft_frame, values=LR_PRESET_LABELS, state="readonly", width=22
        )
        self.lr_combo.current(0)
        self.lr_combo.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=2)

        tk.Label(ft_frame, text="Max Steps:").grid(row=2, column=0, sticky="w")
        self.ft_steps_var = tk.IntVar(value=8)
        tk.Spinbox(
            ft_frame, from_=1, to=32, textvariable=self.ft_steps_var, width=6
        ).grid(row=2, column=1, sticky="w", padx=(6, 0), pady=2)

        self.btn_train_sketch = tk.Button(
            ft_frame,
            text="Train Drawing on FPGA (0xBB)",
            command=self.train_current_drawing,
        )
        self.btn_train_sketch.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ft_frame.columnconfigure(1, weight=1)

        right_col = tk.Frame(outer, width=460)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        conn_frame = tk.LabelFrame(
            right_col, text="FPGA Target & High-Speed Link", padx=8, pady=6
        )
        conn_frame.pack(fill=tk.X)

        self.sim_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            conn_frame,
            text="Offline Bit-Exact FPGA Emulator (no COM6 board needed)",
            variable=self.sim_var,
            command=self._on_toggle_backend,
        ).grid(row=0, column=0, columnspan=5, sticky="w")

        tk.Label(conn_frame, text="Port:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.port_var = tk.StringVar(value=DEFAULT_SERIAL_PORT)
        tk.Entry(conn_frame, textvariable=self.port_var, width=7).grid(
            row=1, column=1, sticky="w", padx=4, pady=(4, 0)
        )

        tk.Label(conn_frame, text="Baud:").grid(row=1, column=2, sticky="w", pady=(4, 0))
        self.baud_combo = ttk.Combobox(
            conn_frame,
            values=[str(DEFAULT_BAUD_RATE), str(MID_BAUD_RATE), str(LEGACY_BAUD_RATE)],
            width=9,
        )
        self.baud_combo.set(str(DEFAULT_BAUD_RATE))
        self.baud_combo.grid(row=1, column=3, sticky="w", padx=4, pady=(4, 0))

        tk.Button(
            conn_frame, text="Reconnect", command=self._on_toggle_backend
        ).grid(row=1, column=4, sticky="e", padx=(6, 0), pady=(4, 0))

        self.sparse_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            conn_frame,
            text="Enable 8-Byte Bitmask Sparse Compression + 8-Slot Ping-Pong",
            variable=self.sparse_var,
        ).grid(row=2, column=0, columnspan=5, sticky="w", pady=(2, 0))

        self.conn_status_label = tk.Label(
            conn_frame, text="", fg="#1f6f2e", font=("Consolas", 9)
        )
        self.conn_status_label.grid(row=3, column=0, columnspan=5, sticky="w", pady=(2, 0))

        scratch_frame = tk.LabelFrame(
            right_col,
            text="Train From Absolute Zero (0xCC + Pipelined Dataset Stream)",
            padx=8,
            pady=8,
        )
        scratch_frame.pack(fill=tk.X, pady=8)

        self.btn_wipe = tk.Button(
            scratch_frame,
            text="Wipe to Random Weights (0xCC)",
            command=self.wipe_weights_prompt,
        )
        self.btn_wipe.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 6))

        tk.Label(scratch_frame, text="Classes:").grid(row=1, column=0, sticky="w")
        self.num_classes_var = tk.IntVar(value=32)
        tk.Spinbox(
            scratch_frame, from_=2, to=32, textvariable=self.num_classes_var, width=5
        ).grid(row=1, column=1, sticky="w", padx=(4, 10))

        tk.Label(scratch_frame, text="Samples/Cls:").grid(row=1, column=2, sticky="w")
        self.samples_per_cls_var = tk.IntVar(value=500)
        tk.Spinbox(
            scratch_frame,
            from_=10,
            to=8000,
            increment=100,
            textvariable=self.samples_per_cls_var,
            width=6,
        ).grid(row=1, column=3, sticky="w", padx=(4, 0))

        tk.Label(scratch_frame, text="Epochs:").grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.epochs_var = tk.IntVar(value=40)
        tk.Spinbox(
            scratch_frame, from_=1, to=50, textvariable=self.epochs_var, width=5
        ).grid(row=2, column=1, sticky="w", padx=(4, 10), pady=(4, 0))

        self.wipe_first_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            scratch_frame, text="Send 0xCC wipe first", variable=self.wipe_first_var
        ).grid(row=2, column=2, columnspan=2, sticky="w", pady=(4, 0))

        self.fresh_samples_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            scratch_frame,
            text="Fresh sketches/epoch + ±1px shift aug + 8-stage LR & HW L2",
            variable=self.fresh_samples_var,
        ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(2, 0))

        self.reduce_lr_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            scratch_frame,
            text="ReduceLROnPlateau (LR 4→5→6→7)",
            variable=self.reduce_lr_var,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(2, 0))

        tk.Label(scratch_frame, text="Patience:").grid(row=4, column=2, sticky="w", pady=(2, 0))
        self.patience_var = tk.IntVar(value=DEFAULT_REDUCE_LR_PATIENCE)
        tk.Spinbox(
            scratch_frame, from_=1, to=20, textvariable=self.patience_var, width=5
        ).grid(row=4, column=3, sticky="w", padx=(4, 0), pady=(2, 0))

        self.crash_guard_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            scratch_frame,
            text=f"Crash Guard (≥{DEFAULT_CRASH_MAX_DROP:.0f}% drop)",
            variable=self.crash_guard_var,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 0))

        self.export_csv_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            scratch_frame,
            text="Append CSV logs (MATLAB)",
            variable=self.export_csv_var,
        ).grid(row=5, column=2, columnspan=2, sticky="w", pady=(2, 0))

        btn_row = tk.Frame(scratch_frame)
        btn_row.grid(row=6, column=0, columnspan=4, sticky="ew", pady=(6, 4))

        self.btn_dataset_train = tk.Button(
            btn_row,
            text="Train From Scratch (Dataset)",
            command=self.start_dataset_training,
        )
        self.btn_dataset_train.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_stop = tk.Button(
            btn_row,
            text="Stop",
            width=8,
            state=tk.DISABLED,
            command=self.request_stop_training,
        )
        self.btn_stop.pack(side=tk.LEFT)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            scratch_frame, variable=self.progress_var, maximum=100.0
        )
        self.progress_bar.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(4, 0))

        status_frame = tk.LabelFrame(
            right_col, text="Prediction Telemetry & Training Log", padx=8, pady=6
        )
        status_frame.pack(fill=tk.BOTH, expand=True)

        self.status_text = tk.Text(
            status_frame,
            width=58,
            height=15,
            font=("Consolas", 9),
            state=tk.DISABLED,
            wrap=tk.WORD,
        )
        self.status_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(status_frame, command=self.status_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.status_text.configure(yscrollcommand=scroll.set)

        self._set_status(
            "Ready (2,000,000 Baud + 8-Slot Ping-Pong + 8-Byte Bitmask Sparse).\n"
            "- Draw on the canvas (or click 'Load Sample') and click 'Predict'.\n"
            "- Pick a Target Label and click 'Train Drawing on FPGA (0xBB)' to fine-tune.\n"
            "- Click 'Train From Scratch (Dataset)' — logs append to training_logs.csv & val_predictions.csv."
        )

    # ========================================================
    # CONNECTION & LOG HELPERS
    # ========================================================

    def _set_status(self, message: str, append: bool = False) -> None:
        self.status_text.configure(state=tk.NORMAL)
        if not append:
            self.status_text.delete("1.0", tk.END)
        self.status_text.insert(tk.END, message + ("\n" if not message.endswith("\n") else ""))
        self.status_text.see(tk.END)
        self.status_text.configure(state=tk.DISABLED)

    def _selected_baud(self) -> int:
        try:
            return int(self.baud_combo.get().strip())
        except Exception:
            return DEFAULT_BAUD_RATE

    def _reconnect_transport(self, initial: bool = False) -> None:
        with self.tpu_lock:
            if self.tpu is not None:
                self.tpu.close()

            use_sim = bool(self.sim_var.get())
            port = self.port_var.get().strip() or DEFAULT_SERIAL_PORT
            baud = self._selected_baud()
            self.tpu = FPGATPUTransport(
                port=port,
                baudrate=baud,
                simulate=use_sim,
                base_dir=BASE_DIR,
            )

            if use_sim:
                self.tpu.open()
                self.conn_status_label.config(
                    text="Active: Offline Bit-Exact INT8 FPGA Emulator",
                    fg="#0b5cad",
                )
                return

            try:
                self.tpu.open()
                self.conn_status_label.config(
                    text=f"Active: Basys 3 ({port} @ {baud:,} baud, 8-slot Ping-Pong)",
                    fg="#1f6f2e",
                )
            except Exception as exc:
                if initial:
                    self.sim_var.set(True)
                    self.tpu = FPGATPUTransport(
                        port=port,
                        baudrate=baud,
                        simulate=True,
                        base_dir=BASE_DIR,
                    )
                    self.tpu.open()
                    self.conn_status_label.config(
                        text=f"{port} not detected — switched to Offline FPGA Emulator",
                        fg="#9c5700",
                    )
                else:
                    self.conn_status_label.config(
                        text=f"Serial open failed on {port}: {exc}",
                        fg="#b00020",
                    )
                    messagebox.showwarning("UART Connection Error", str(exc))

    def _on_toggle_backend(self) -> None:
        if self.training_active:
            messagebox.showinfo(
                "Training Active",
                "Stop the active dataset training run before switching backends.",
            )
            return
        self._reconnect_transport(initial=False)

    def _on_close(self) -> None:
        self.stop_requested = True
        with self.tpu_lock:
            if self.tpu is not None:
                self.tpu.close()
        self.root.destroy()

    # ========================================================
    # CANVAS DRAWING & SAMPLE LOADING
    # ========================================================

    def start_stroke(self, event) -> None:
        self.last_x = event.x
        self.last_y = event.y
        r = BRUSH_WIDTH // 2
        self.canvas.create_oval(
            event.x - r, event.y - r, event.x + r, event.y + r,
            fill="white", outline="white",
        )
        self.draw.ellipse((event.x - r, event.y - r, event.x + r, event.y + r), fill=255)

    def paint(self, event) -> None:
        if self.last_x is None or self.last_y is None:
            self.start_stroke(event)
            return
        self.canvas.create_line(
            self.last_x, self.last_y, event.x, event.y,
            fill="white", width=BRUSH_WIDTH, capstyle=tk.ROUND, smooth=True,
        )
        self.draw.line((self.last_x, self.last_y, event.x, event.y), fill=255, width=BRUSH_WIDTH)
        r = BRUSH_WIDTH / 2
        self.draw.ellipse((event.x - r, event.y - r, event.x + r, event.y + r), fill=255)
        self.last_x = event.x
        self.last_y = event.y

    def end_stroke(self, _event) -> None:
        self.last_x = None
        self.last_y = None

    def clear(self) -> None:
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

    def load_random_class_sample(self) -> None:
        target_cls = max(0, self.target_combo.current())
        cls_name = self.labels[target_cls]
        npy_path = DATA_DIR / f"{cls_name}.npy"
        if not npy_path.exists():
            messagebox.showerror("Dataset Missing", f"Could not find {npy_path}")
            return

        arr = np.load(npy_path, mmap_mode="r")
        idx = int(self.rng.integers(0, len(arr)))
        sample_28 = np.asarray(arr[idx], dtype=np.uint8).reshape(MODEL_SIZE, MODEL_SIZE)

        upscaled = Image.fromarray(sample_28, mode="L").resize(
            (CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.NEAREST
        )
        self.image = upscaled.copy()
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.delete("all")
        scale = CANVAS_SIZE // MODEL_SIZE
        for r in range(MODEL_SIZE):
            for c in range(MODEL_SIZE):
                v = int(sample_28[r, c])
                if v > 0:
                    hex_c = f"#{v:02x}{v:02x}{v:02x}"
                    self.canvas.create_rectangle(
                        c * scale, r * scale, (c + 1) * scale, (r + 1) * scale,
                        fill=hex_c, outline=hex_c,
                    )

        comp_len = len(encode_bitmask_sparse(sample_28.reshape(-1)))
        self._set_status(
            f"Loaded sample #{idx:,} from '{cls_name}.npy' (class {target_cls}).\n"
            f"8-byte bitmask size: {comp_len} B vs 784 B raw ({784 / max(1, comp_len):.2f}x smaller)."
        )

    # ========================================================
    # IMAGE PREPROCESSING & LOCAL BASELINE INFERENCE
    # ========================================================

    def prepare_input(self) -> np.ndarray:
        small = self.image.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=np.float32) / 255.0
        if INVERT_IMAGE:
            pixels = 1.0 - pixels
        quantized = np.rint(pixels / float(self.input_scale) + int(self.input_zero_point))
        return np.clip(quantized, -128, 127).astype(np.int8).reshape(IMAGE_SIZE)

    def to_fpga_bytes(self, pixels: np.ndarray) -> np.ndarray:
        adjusted = pixels.astype(np.int16) - int(self.input_zero_point)
        return np.clip(adjusted, 0, 255).astype(np.uint8)

    def run_local_inference(self, pixels: np.ndarray) -> tuple[int, float]:
        if self.interpreter is not None:
            model_input = pixels.reshape(1, IMAGE_SIZE)
            t0 = time.perf_counter()
            self.interpreter.set_tensor(self.input_info["index"], model_input)
            self.interpreter.invoke()
            scores = self.interpreter.get_tensor(self.output_info["index"]).reshape(-1)
            pred = int(np.argmax(scores))
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            return pred, cpu_ms

        fpga_u8 = self.to_fpga_bytes(pixels)
        t0 = time.perf_counter()
        pred = self.frozen_baseline.predict(fpga_u8)
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        return pred, cpu_ms

    # ========================================================
    # PREDICT, LIVE FINE-TUNE, WIPE
    # ========================================================

    def predict_drawing(self) -> None:
        if self.training_active:
            messagebox.showinfo("Busy", "Dataset training is currently running.")
            return
        try:
            pixels = self.prepare_input()
            fpga_pixels = self.to_fpga_bytes(pixels)
            allow_sparse = bool(self.sparse_var.get())
            local_cls, cpu_ms = self.run_local_inference(pixels)

            with self.tpu_lock:
                fpga_cls, tx_ms = self.tpu.predict(fpga_pixels, allow_sparse=allow_sparse)

            local_label = self.labels[local_cls]
            fpga_label = self.labels[fpga_cls]
            comparison = "MATCH" if local_cls == fpga_cls else "DIFFERENT (Updated Weights)"
            speedup = cpu_ms / FPGA_INFERENCE_TIME_MS if FPGA_INFERENCE_TIME_MS > 0 else 0.0
            comp_len = len(encode_bitmask_sparse(fpga_pixels)) if allow_sparse else IMAGE_SIZE
            sent_bytes = 1 + min(comp_len, IMAGE_SIZE)
            wire_ms = (sent_bytes * 10 / max(1, self._selected_baud())) * 1000.0

            self._set_status(
                f"=== PREDICTION RESULT ===\n"
                f"Frozen Pre-Trained  : {local_label} (class {local_cls})\n"
                f"Trainable FPGA TPU  : {fpga_label} (class {fpga_cls})\n"
                f"Status              : {comparison}\n\n"
                f"Payload Sent        : {sent_bytes} B / 785 B ({785 / sent_bytes:.2f}x)\n"
                f"CPU Baseline time   : {cpu_ms:.4f} ms\n"
                f"FPGA hardware time  : {FPGA_INFERENCE_TIME_MS:.4f} ms ({FPGA_INFERENCE_CYCLES:,} cycles)\n"
                f"End-to-end call     : {tx_ms:.3f} ms (UART wire: {wire_ms:.3f} ms)\n"
                f"FPGA vs CPU speedup : {speedup:.2f}x"
            )
        except Exception as exc:
            messagebox.showerror("Prediction Failed", str(exc))

    def train_current_drawing(self) -> None:
        if self.training_active:
            messagebox.showinfo("Busy", "Dataset training is currently running.")
            return
        try:
            pixels = self.prepare_input()
            fpga_pixels = self.to_fpga_bytes(pixels)
            target_cls = max(0, self.target_combo.current())
            lr_preset = max(0, self.lr_combo.current())
            max_steps = max(1, int(self.ft_steps_var.get()))
            target_name = self.labels[target_cls]

            with self.tpu_lock:
                before_cls, _ = self.tpu.predict(
                    fpga_pixels, allow_sparse=bool(self.sparse_var.get())
                )
                log_lines = [
                    "=== 0xBB LIVE SKETCH FINE-TUNING ===",
                    f"Target Class : {target_cls} ({target_name}) | LR Preset: {lr_preset}",
                    f"Before Train : {self.labels[before_cls]} (class {before_cls})",
                ]

                final_cls = before_cls
                steps_run = 0
                t0 = time.perf_counter()

                for step in range(1, max_steps + 1):
                    steps_run = step
                    final_cls, step_ms = self.tpu.train_sample(
                        fpga_pixels, target_cls, lr_preset=lr_preset
                    )
                    log_lines.append(
                        f"  Step {step:2d} -> FPGA predicts: {self.labels[final_cls]} "
                        f"(class {final_cls}) [{step_ms:.2f} ms]"
                    )
                    if final_cls == target_cls:
                        break

                total_ms = (time.perf_counter() - t0) * 1000.0

            outcome = (
                f"CONVERGED to '{target_name}' in {steps_run} step(s) ({total_ms:.1f} ms)!"
                if final_cls == target_cls
                else f"Reached {steps_run} steps -> current prediction: '{self.labels[final_cls]}'."
            )
            log_lines.append(f"\nResult: {outcome}")
            self._set_status("\n".join(log_lines))
        except Exception as exc:
            messagebox.showerror("0xBB Fine-Tuning Failed", str(exc))

    def wipe_weights_prompt(self) -> None:
        if self.training_active:
            messagebox.showinfo("Busy", "Dataset training is currently running.")
            return
        ok = messagebox.askyesno(
            "Confirm 0xCC Blank-Slate Wipe",
            "Send 0xCC to wipe all 104,448 TPU weights to zero-mean random [-15..+15] "
            "and zero all 160 biases?",
        )
        if not ok:
            return
        try:
            with self.tpu_lock:
                _, wipe_ms = self.tpu.randomize_weights()
            self._set_status(
                f"=== 0xCC BLANK-SLATE INITIALIZATION COMPLETE ===\n"
                f"Randomized 104,448 INT8 weights in [-15..+15] and zeroed 160 biases "
                f"in {wipe_ms:.2f} ms."
            )
        except Exception as exc:
            messagebox.showerror("0xCC Randomize Failed", str(exc))

    # ========================================================
    # PIPELINED MULTI-EPOCH DATASET SCRATCH TRAINER
    # ========================================================

    def _set_controls_state(self, running: bool) -> None:
        state_normal = tk.DISABLED if running else tk.NORMAL
        self.btn_predict.config(state=state_normal)
        self.btn_sample.config(state=state_normal)
        self.btn_train_sketch.config(state=state_normal)
        self.btn_wipe.config(state=state_normal)
        self.btn_dataset_train.config(state=state_normal)
        self.btn_stop.config(state=tk.NORMAL if running else tk.DISABLED)

    def request_stop_training(self) -> None:
        self.stop_requested = True
        self._set_status("Stop requested — draining in-flight Ping-Pong window...", append=True)

    def start_dataset_training(self) -> None:
        if self.training_active:
            return
        try:
            num_classes = max(2, min(32, int(self.num_classes_var.get())))
            samples_per_cls = max(5, int(self.samples_per_cls_var.get()))
            epochs = max(1, int(self.epochs_var.get()))
            do_wipe = bool(self.wipe_first_var.get())
            allow_sparse = bool(self.sparse_var.get())
            fresh_each_ep = bool(self.fresh_samples_var.get())
            reduce_lr = bool(self.reduce_lr_var.get())
            patience = max(1, int(self.patience_var.get()))
            crash_guard = bool(self.crash_guard_var.get())
            export_csv = bool(self.export_csv_var.get())
        except ValueError as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        self.training_active = True
        self.stop_requested = False
        self.progress_var.set(0.0)
        self._set_controls_state(running=True)

        worker = threading.Thread(
            target=self._dataset_training_worker,
            args=(
                num_classes,
                samples_per_cls,
                epochs,
                do_wipe,
                allow_sparse,
                fresh_each_ep,
                reduce_lr,
                patience,
                crash_guard,
                DEFAULT_CRASH_MAX_DROP,
                export_csv,
            ),
            daemon=True,
        )
        worker.start()

    def _ui_log(self, msg: str, append: bool = True, progress: float | None = None) -> None:
        def _apply():
            self._set_status(msg, append=append)
            if progress is not None:
                self.progress_var.set(progress)

        self.root.after(0, _apply)

    def _dataset_training_worker(
        self,
        num_classes: int,
        samples_per_cls: int,
        epochs: int,
        do_wipe: bool,
        allow_sparse: bool,
        fresh_each_ep: bool = True,
        reduce_lr: bool = True,
        patience: int = DEFAULT_REDUCE_LR_PATIENCE,
        crash_guard: bool = True,
        max_drop: float = DEFAULT_CRASH_MAX_DROP,
        export_csv: bool = True,
    ) -> None:
        val_per_cls = FIXED_VAL_PER_CLASS
        win = PING_PONG_WINDOW if allow_sparse else 8
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{num_classes}cls_{samples_per_cls}spc"
        epoch_rows: list[dict] = []
        last_val_preds: np.ndarray | None = None
        y_val: np.ndarray | None = None

        try:
            rlr_info = f"ReduceLROnPlateau: ON (patience={patience})" if reduce_lr else "ReduceLROnPlateau: OFF"
            cg_info = f"Crash Guard: ON (≥{max_drop:.1f}% drop)" if crash_guard else "Crash Guard: OFF (full run)"
            self._ui_log(
                f"=== PIPELINED TRAINING ({num_classes} cls, {samples_per_cls}/cls, "
                f"{epochs} ep, val={val_per_cls}/cls) ===\n"
                f"Run ID: {run_id}\n"
                f"{rlr_info} | {cg_info}\n"
                f"Loading & bitmask-encoding sketches from {DATA_DIR.name}/...",
                append=False,
                progress=0.0,
            )

            x_train, y_train, x_val, y_val = load_quickdraw_subset(
                data_dir=DATA_DIR,
                num_classes=num_classes,
                train_per_class=samples_per_cls,
                val_per_class=val_per_cls,
            )

            train_sparse = [encode_bitmask_sparse(x) for x in x_train] if allow_sparse else None
            val_sparse = [encode_bitmask_sparse(x) for x in x_val] if allow_sparse else None
            if train_sparse is not None:
                avg_b = float(np.mean([min(len(b), IMAGE_SIZE) for b in train_sparse]))
                self._ui_log(
                    f"8-Byte Bitmask Avg: {avg_b:.0f} B / {IMAGE_SIZE} B "
                    f"({IMAGE_SIZE / max(1.0, avg_b):.2f}x smaller) | Window={win}"
                )

            total_steps = epochs * len(x_train)

            with PreventWindowsSleep(), self.tpu_lock:
                if not self.tpu.simulate:
                    self.tpu._resync_uart()

                pre_acc = evaluate_accuracy(
                    self.tpu, x_val, y_val, encoded_sparse=val_sparse,
                    allow_sparse=allow_sparse, window_size=win,
                )
                self._ui_log(f"Before run Val Acc : {pre_acc:6.2f}%")

                if do_wipe and not self.stop_requested:
                    _, wipe_ms = self.tpu.randomize_weights()
                    ep0_acc = evaluate_accuracy(
                        self.tpu, x_val, y_val, encoded_sparse=val_sparse,
                        allow_sparse=allow_sparse, window_size=win,
                    )
                    self._ui_log(
                        f"0xCC Wipe ({wipe_ms:.1f} ms) -> Epoch 0 Val Acc: {ep0_acc:6.2f}% "
                        f"(chance ~{100.0 / num_classes:.1f}%)"
                    )

                rng = np.random.default_rng(123)
                final_val_acc = pre_acc
                best_val_acc = -1.0
                best_epoch = 0
                no_improve_epochs = 0
                prev_lr_preset: int | None = None
                min_lr_rank = 0
                crash_stopped = False
                t_run = time.perf_counter()

                for ep in range(1, epochs + 1):
                    if self.stop_requested:
                        break

                    sched_lr = select_lr_preset(ep, epochs)
                    eff_rank = max(LR_TO_RANK[sched_lr], min_lr_rank)
                    lr_preset = LR_LADDER[eff_rank]

                    if lr_preset != prev_lr_preset:
                        no_improve_epochs = 0
                        prev_lr_preset = lr_preset

                    if fresh_each_ep and ep > 1:
                        x_ep, y_train = load_quickdraw_epoch_slice(
                            data_dir=DATA_DIR,
                            num_classes=num_classes,
                            samples_per_class=samples_per_cls,
                            epoch_idx_0based=ep - 1,
                        )
                    else:
                        x_ep = x_train

                    if fresh_each_ep and lr_preset not in (5, 6, 7):
                        x_ep_used = augment_shift_batch(x_ep, rng, max_shift=1)
                    else:
                        x_ep_used = x_ep

                    train_sparse_ep = (
                        [encode_bitmask_sparse(x) for x in x_ep_used]
                        if allow_sparse
                        else None
                    )
                    perm = rng.permutation(len(x_ep_used))
                    base_done = (ep - 1) * len(x_ep_used)

                    def _on_prog(ep_done: int, base: int = base_done) -> None:
                        pct = 100.0 * (base + ep_done) / max(1, total_steps)
                        self.root.after(0, lambda p=pct: self.progress_var.set(p))

                    t_ep = time.perf_counter()
                    hits, done_n, _ = self.tpu.train_epoch_pipelined(
                        x_train=x_ep_used,
                        y_train=y_train,
                        perm=perm,
                        lr_preset=lr_preset,
                        encoded_sparse=train_sparse_ep,
                        allow_sparse=allow_sparse,
                        window_size=win,
                        stop_check=lambda: self.stop_requested,
                        progress_cb=_on_prog,
                    )

                    if self.stop_requested:
                        break

                    ep_sec = time.perf_counter() - t_ep

                    # Evaluate held-out validation & retain predictions for MATLAB confusion matrix
                    val_preds = self.tpu.predict_batch_pipelined(
                        x_val,
                        encoded_sparse=val_sparse,
                        allow_sparse=allow_sparse,
                        window_size=win,
                    )
                    last_val_preds = val_preds
                    final_val_acc = (100.0 * int(np.sum(val_preds == y_val))) / max(1, len(y_val))
                    online_acc = 100.0 * hits / max(1, done_n)
                    img_per_sec = done_n / max(1e-6, ep_sec)

                    epoch_rows.append(
                        {
                            "run_id": run_id,
                            "epoch": ep,
                            "lr_preset": lr_preset,
                            "val_acc": round(final_val_acc, 4),
                            "online_acc": round(online_acc, 4),
                            "epoch_sec": round(ep_sec, 3),
                            "img_per_sec": round(img_per_sec, 2),
                        }
                    )

                    if final_val_acc > best_val_acc:
                        best_val_acc = final_val_acc
                        best_epoch = ep
                        no_improve_epochs = 0
                    elif lr_preset in (4, 5, 6):
                        no_improve_epochs += 1

                    pct = 100.0 * (ep * len(x_train)) / max(1, total_steps)
                    self._ui_log(
                        f"Epoch {ep:2d}/{epochs} (LR={lr_preset}) | "
                        f"Val Acc: {final_val_acc:6.2f}% | "
                        f"Online: {online_acc:5.1f}% | "
                        f"{ep_sec:.1f}s",
                        progress=pct,
                    )

                    # Crash-only guard (post-warmup LR=3..7)
                    if crash_guard and lr_preset in (3, 4, 5, 6, 7):
                        if max_drop > 0.0 and (best_val_acc - final_val_acc) >= max_drop:
                            self._ui_log(
                                f"[Crash Guard] Val Acc dropped {best_val_acc - final_val_acc:.2f}% "
                                f"below peak ({best_val_acc:.2f}% at Ep {best_epoch})."
                            )
                            crash_stopped = True
                            break

                    # ReduceLROnPlateau: step down LR=4 -> 5 -> 6 -> 7 instead of halting
                    if reduce_lr and lr_preset in (4, 5, 6) and patience > 0:
                        if no_improve_epochs >= patience:
                            next_rank = min(len(LR_LADDER) - 1, eff_rank + 1)
                            if next_rank > eff_rank:
                                min_lr_rank = next_rank
                                no_improve_epochs = 0
                                self._ui_log(
                                    f"[ReduceLR] Plateaued {patience} ep in LR={lr_preset} "
                                    f"-> stepping down to LR={LR_LADDER[next_rank]} next epoch."
                                )

                total_sec = time.perf_counter() - t_run

            # Append telemetry & final validation predictions to single master CSV files
            csv_msg = ""
            if export_csv and epoch_rows:
                append_run_to_csv(
                    TRAINING_LOG_CSV,
                    ["run_id", "epoch", "lr_preset", "val_acc", "online_acc", "epoch_sec", "img_per_sec"],
                    epoch_rows,
                )
                csv_files = [TRAINING_LOG_CSV.name]
                if last_val_preds is not None and y_val is not None:
                    pred_rows = [
                        {
                            "run_id": run_id,
                            "y_true_id": int(yt),
                            "y_pred_id": int(yp),
                            "y_true_label": CLASSES[int(yt)],
                            "y_pred_label": CLASSES[int(yp)],
                        }
                        for yt, yp in zip(y_val, last_val_preds)
                    ]
                    append_run_to_csv(
                        VAL_PREDICTIONS_CSV,
                        ["run_id", "y_true_id", "y_pred_id", "y_true_label", "y_pred_label"],
                        pred_rows,
                    )
                    csv_files.append(VAL_PREDICTIONS_CSV.name)
                csv_msg = f"\nAppended run '{run_id}' to: {', '.join(csv_files)}"

            if self.stop_requested:
                peak_str = (
                    f" | Peak Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})"
                    if best_epoch > 0
                    else ""
                )
                self._ui_log(f"\nTraining stopped by user.{peak_str}{csv_msg}")
            elif crash_stopped:
                self._ui_log(
                    f"\nCRASH-STOPPED in {total_sec:.1f}s! "
                    f"Final Val Acc: {final_val_acc:.2f}% | "
                    f"Peak Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch}){csv_msg}",
                    progress=100.0,
                )
            else:
                self._ui_log(
                    f"\nCOMPLETE in {total_sec:.1f}s! "
                    f"Final Val Acc: {final_val_acc:.2f}% | "
                    f"Peak Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch}){csv_msg}",
                    progress=100.0,
                )

        except Exception as exc:
            self._ui_log(f"\nERROR: {exc}")
        finally:
            def _finish():
                self.training_active = False
                self._set_controls_state(running=False)

            self.root.after(0, _finish)


if __name__ == "__main__":
    root = tk.Tk()
    app = QuickDrawTrainApp(root)
    if root.winfo_exists():
        root.mainloop()
