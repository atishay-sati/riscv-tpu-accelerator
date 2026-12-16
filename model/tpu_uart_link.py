"""
Shared UART hardware link + bit-accurate INT8 FPGA TPU emulator.

Supports all three Basys 3 UART commands implemented in Stage C:
  - 0xAA + 784 pixel bytes               -> Predict (returns predicted_class)
  - 0xBB + param_byte + 784 pixel bytes  -> On-chip SGD train step + re-predict
      param_byte[4:0] = target_class (0..31)
      param_byte[7:5] = lr_preset    (0..3)
  - 0xCC                                 -> Wipe & randomize all 104,448 weights
                                            in [-15..+15] and zero all 160 biases
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import time
import numpy as np

try:
    import serial
except ImportError:
    serial = None


# ============================================================
# CONSTANTS & CLASS LABELS
# ============================================================

DEFAULT_SERIAL_PORT = "COM6"
DEFAULT_BAUD_RATE = 921600
IMAGE_SIZE = 784

HEADER_PREDICT = 0xAA
HEADER_TRAIN = 0xBB
HEADER_RAND_INIT = 0xCC


class PreventWindowsSleep:
    """
    Prevents Windows from entering sleep or USB idle suspend during
    multi-minute UART dataset training runs.
    """

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002

    def __enter__(self) -> "PreventWindowsSleep":
        if sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(
                    self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED | self.ES_DISPLAY_REQUIRED
                )
            except Exception:
                pass
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            except Exception:
                pass


def _sanitize_uart_pixels(u8: np.ndarray) -> bytes:
    """
    Nudges grayscale values 0xAA (170), 0xBB (187), and 0xCC (204) by +1 LSB
    (0.39% brightness) so pixel payloads can NEVER be mistaken for UART command
    headers (especially 0xCC weight-wipe!) if a USB sleep/framing glitch occurs.
    """
    clean = u8.copy()
    clean[clean == HEADER_PREDICT] = HEADER_PREDICT + 1
    clean[clean == HEADER_TRAIN] = HEADER_TRAIN + 1
    clean[clean == HEADER_RAND_INIT] = HEADER_RAND_INIT + 1
    return clean.tobytes()

# Learning-rate presets matching firmware/program.c:
#   preset -> (out_lr_shift, hid_lr_shift, err_shift)
LR_PRESETS = {
    0: (12, 13, 7),  # Default fine-tuning LR
    1: (10, 11, 6),  # Fast scratch-init LR (Epochs 1-3)
    2: (11, 12, 6),  # Medium scratch LR    (Epochs 4-6)
    3: (13, 14, 7),  # Gentle polish LR     (Epochs 7-8+)
}

CLASSES = [
    "apple", "tree", "banana", "strawberry", "cake",
    "bicycle", "airplane", "chair", "table", "clock",
    "house", "umbrella", "flower", "sun", "star", "cloud",
    "guitar", "mug", "eyeglasses", "ladder", "pencil",
    "candle", "rainbow", "lightning", "envelope", "scissors",
    "sailboat", "fork", "door", "mountain", "crown", "sword",
]

# Exact 32-entry combinational exp LUT from tpu_training_controller.sv
SOFTMAX_EXP_LUT = np.array([
    256, 217, 183, 155, 131, 111, 94, 80,
    67, 57, 48, 41, 35, 29, 25, 21,
    18, 15, 13, 11, 9, 8, 7, 6,
    5, 4, 3, 3, 2, 2, 2, 1,
], dtype=np.int32)


def _load_signed_hex_mem(path: Path, bits: int) -> np.ndarray:
    vals = []
    sign_bit = 1 << (bits - 1)
    mod = 1 << bits
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        v = int(s, 16)
        if v >= sign_bit:
            v -= mod
        vals.append(v)
    return np.array(vals, dtype=np.int64)


# ============================================================
# BIT-ACCURATE OFFLINE FPGA TPU EMULATOR
# ============================================================

class SimulatedFPGATPU:
    """
    Mirrors the exact INT8 hardware datapath of tpu_top.sv,
    requantize_int8.sv, and tpu_training_controller.sv so
    fine-tuning and 0xCC scratch training can be verified offline
    when the Basys 3 board is not connected to COM6.
    """

    def __init__(self, base_dir: Path | None = None, seed: int = 0xA5C3E1):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.rng = np.random.default_rng(seed)
        self.scratch_mode_active = False
        self.last_prediction = 0
        self._load_pretrained_params()

    def _load_pretrained_params(self) -> None:
        param_dir = self.base_dir / "fpga_params"
        self.w_hid = np.load(param_dir / "hidden_weights_int8.npy").astype(np.int32)
        self.b_hid = np.load(param_dir / "hidden_biases_int32.npy").astype(np.int64)
        self.w_out = np.load(param_dir / "output_weights_int8.npy").astype(np.int32)
        self.b_out = np.load(param_dir / "output_biases_int32.npy").astype(np.int64)

        self.hid_mult_orig = _load_signed_hex_mem(
            param_dir / "dense_layer_test" / "hidden_multipliers.mem", 32
        )
        self.hid_shift_orig = _load_signed_hex_mem(
            param_dir / "dense_layer_test" / "hidden_shifts.mem", 8
        )
        self.out_mult_orig = _load_signed_hex_mem(
            param_dir / "output_layer_test" / "output_multipliers.mem", 32
        )
        self.out_shift_orig = _load_signed_hex_mem(
            param_dir / "output_layer_test" / "output_shifts.mem", 8
        )
        self.scratch_mode_active = False

    @staticmethod
    def _requantize_vec(
        acc: np.ndarray,
        mult: np.ndarray,
        shift: np.ndarray,
        zero_point: int,
        relu: bool,
    ) -> np.ndarray:
        """Exact match of requantize_int8.sv pipeline."""
        prod = acc.astype(np.int64) * mult.astype(np.int64)
        high = np.where(
            prod >= 0,
            (prod + (1 << 30)) >> 31,
            (prod + (1 - (1 << 30))) >> 31,
        )

        rshift = -shift.astype(np.int64)
        shifted = high.copy()
        pos_mask = rshift > 0
        if np.any(pos_mask):
            rs = rshift[pos_mask]
            hv = high[pos_mask]
            mask = (1 << rs) - 1
            rem = hv & mask
            thresh = (mask >> 1) + (hv < 0).astype(np.int64)
            s = (hv >> rs) + (rem > thresh).astype(np.int64)
            shifted[pos_mask] = s

        val = shifted + zero_point
        if relu:
            val = np.maximum(val, zero_point)
        return np.clip(val, -128, 127).astype(np.int32)

    def _forward(self, u_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        if self.scratch_mode_active:
            h_mult = np.full(128, 0x60000000, dtype=np.int64)
            h_shift = np.full(128, -13, dtype=np.int64)
            o_mult = np.full(32, 0x60000000, dtype=np.int64)
            o_shift = np.full(32, -7, dtype=np.int64)
        else:
            h_mult = self.hid_mult_orig
            h_shift = self.hid_shift_orig
            o_mult = self.out_mult_orig
            o_shift = self.out_shift_orig

        acc_h = self.b_hid + (self.w_hid @ u_x.astype(np.int64))
        q_h = self._requantize_vec(acc_h, h_mult, h_shift, zero_point=-128, relu=True)
        u_h = (q_h + 128).astype(np.int32)  # Unsigned [0..255] in hidden_activation_buffer

        acc_o = self.b_out + (self.w_out @ u_h.astype(np.int64))
        scores = self._requantize_vec(acc_o, o_mult, o_shift, zero_point=39, relu=False)

        pred = int(np.argmax(scores))
        self.last_prediction = pred
        return u_h, scores, pred

    def _stochastic_weight_update(
        self, weights: np.ndarray, grad: np.ndarray, lr_shift: int
    ) -> np.ndarray:
        is_neg = grad < 0
        mag = np.abs(grad).astype(np.int64)

        if lr_shift == 0:
            step_mag = mag
        else:
            int_part = mag >> lr_shift
            mask = (1 << lr_shift) - 1
            rem = mag & mask
            thresh = self.rng.integers(0, 1 << lr_shift, size=grad.shape, dtype=np.int64)
            round_up = (rem > thresh).astype(np.int64)
            step_mag = int_part + round_up

        step_clamped = np.minimum(step_mag, 255)
        signed_step = np.where(is_neg, -step_clamped, step_clamped)
        return np.clip(weights.astype(np.int64) - signed_step, -128, 127).astype(np.int32)

    def randomize_weights(self) -> int:
        """0xCC: Exact zero-mean [-15..+15] weight init & zero biases."""
        raw_out = self.rng.integers(-16, 16, size=self.w_out.shape, dtype=np.int32)
        raw_hid = self.rng.integers(-16, 16, size=self.w_hid.shape, dtype=np.int32)
        self.w_out = np.where(raw_out == -16, 0, raw_out).astype(np.int32)
        self.w_hid = np.where(raw_hid == -16, 0, raw_hid).astype(np.int32)
        self.b_out.fill(0)
        self.b_hid.fill(0)
        self.scratch_mode_active = True
        return self.last_prediction

    def predict(self, fpga_pixels: np.ndarray) -> int:
        """0xAA: Forward inference on 784 unsigned pixel bytes."""
        _, _, pred = self._forward(fpga_pixels.reshape(IMAGE_SIZE))
        return pred

    def train_step(self, fpga_pixels: np.ndarray, target_class: int, lr_preset: int = 0) -> int:
        """0xBB: Forward -> Hardware Softmax+CE Backprop -> Re-infer."""
        u_x = fpga_pixels.reshape(IMAGE_SIZE).astype(np.int32)
        u_h, scores, _ = self._forward(u_x)

        out_lr_shift, hid_lr_shift, err_shift = LR_PRESETS.get(lr_preset, LR_PRESETS[0])

        # Step A: Hardware Softmax + Cross-Entropy LUT
        max_s = int(np.max(scores))
        diffs = max_s - scores
        exps = np.where(diffs < 32, SOFTMAX_EXP_LUT[np.minimum(diffs, 31)], 0)
        sum_exp = int(np.sum(exps))
        probs = np.minimum(((exps << 7) + (sum_exp >> 1)) // sum_exp, 127)

        delta_o = probs.astype(np.int32)
        delta_o[target_class] -= 127

        # Step B: Hidden error using ORIGINAL W_o + ReLU mask (u_h != 0)
        err_acc = self.w_out.T @ delta_o
        if err_shift > 0:
            half = 1 << (err_shift - 1)
            rounded = np.where(err_acc >= 0, err_acc + half, err_acc - half)
            shifted = rounded >> err_shift
        else:
            shifted = err_acc
        delta_h = np.where(u_h == 0, 0, np.clip(shifted, -127, 127)).astype(np.int32)

        # Step C: Update Output Biases & Weights in place
        self.b_out = np.clip(
            self.b_out - ((delta_o.astype(np.int64) << 14) >> out_lr_shift),
            -2147483648,
            2147483647,
        )
        grad_out = np.outer(delta_o, u_h)
        self.w_out = self._stochastic_weight_update(self.w_out, grad_out, out_lr_shift)

        # Step D: Update Hidden Biases & Weights in place
        self.b_hid = np.clip(
            self.b_hid - ((delta_h.astype(np.int64) << 14) >> hid_lr_shift),
            -2147483648,
            2147483647,
        )
        grad_hid = np.outer(delta_h, u_x)
        self.w_hid = self._stochastic_weight_update(self.w_hid, grad_hid, hid_lr_shift)

        # Re-run forward inference (matches program.c)
        _, _, new_pred = self._forward(u_x)
        return new_pred


# ============================================================
# UNIFIED TRANSPORT (REAL COM6 SERIAL OR OFFLINE EMULATOR)
# ============================================================

class FPGATPUTransport:
    """
    Manages a persistent high-speed 921,600-baud UART connection to
    the Basys 3 FPGA (or routes to SimulatedFPGATPU when simulate=True).
    """

    def __init__(
        self,
        port: str = DEFAULT_SERIAL_PORT,
        baudrate: int = DEFAULT_BAUD_RATE,
        timeout: float = 2.5,
        simulate: bool = False,
        base_dir: Path | None = None,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.simulate = simulate
        self._ser = None
        self._sim = SimulatedFPGATPU(base_dir=base_dir) if simulate else None

    def open(self) -> None:
        if self.simulate:
            if self._sim is None:
                self._sim = SimulatedFPGATPU()
            return

        if serial is None:
            raise RuntimeError("pyserial is not installed (`pip install pyserial`).")

        if self._ser is None or not self._ser.is_open:
            self._ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                write_timeout=5.0,
            )
            time.sleep(0.08)
            self._ser.reset_input_buffer()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def __enter__(self) -> "FPGATPUTransport":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resync_uart(self) -> None:
        """Flushes any partial FPGA packet state with 785 zero bytes & clears RX."""
        if self._ser is None or not self._ser.is_open:
            return
        self._ser.write(b"\x00" * (IMAGE_SIZE + 1))
        self._ser.flush()
        time.sleep(0.025)
        self._ser.reset_input_buffer()

    def _exchange(self, payload: bytes) -> tuple[int, float]:
        self.open()
        for attempt in range(2):
            if self._ser.in_waiting:
                # Drain any unexpected stale byte so RX stays strictly 1:1 aligned
                self._ser.reset_input_buffer()

            t0 = time.perf_counter()
            sent = self._ser.write(payload)
            if sent != len(payload):
                self._resync_uart()
                if attempt == 0:
                    continue
                raise RuntimeError(f"UART short write: {sent}/{len(payload)} bytes.")

            self._ser.flush()
            resp = self._ser.read(1)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if len(resp) == 1:
                return resp[0] & 0x1F, elapsed_ms

            # Timeout (e.g. USB sleep hiccup dropped bytes) -> resync & retry once
            self._resync_uart()

        raise TimeoutError(f"No response byte received from {self.port} after resync.")

    def predict(self, fpga_pixels: np.ndarray) -> tuple[int, float]:
        """Sends 0xAA + 784 unsigned pixel bytes."""
        u8 = np.asarray(fpga_pixels, dtype=np.uint8).reshape(IMAGE_SIZE)
        if self.simulate:
            t0 = time.perf_counter()
            pred = self._sim.predict(u8)
            return pred, (time.perf_counter() - t0) * 1000.0
        return self._exchange(bytes([HEADER_PREDICT]) + _sanitize_uart_pixels(u8))

    def train_sample(
        self, fpga_pixels: np.ndarray, target_class: int, lr_preset: int = 0
    ) -> tuple[int, float]:
        """Sends 0xBB + param_byte + 784 unsigned pixel bytes."""
        u8 = np.asarray(fpga_pixels, dtype=np.uint8).reshape(IMAGE_SIZE)
        param_byte = ((int(lr_preset) & 0x07) << 5) | (int(target_class) & 0x1F)
        if self.simulate:
            t0 = time.perf_counter()
            pred = self._sim.train_step(u8, int(target_class) & 0x1F, int(lr_preset) & 0x07)
            return pred, (time.perf_counter() - t0) * 1000.0
        return self._exchange(bytes([HEADER_TRAIN, param_byte]) + _sanitize_uart_pixels(u8))

    def randomize_weights(self) -> tuple[int, float]:
        """Sends 0xCC (1-byte wipe & zero-mean random init)."""
        if self.simulate:
            t0 = time.perf_counter()
            ack = self._sim.randomize_weights()
            return ack, (time.perf_counter() - t0) * 1000.0
        return self._exchange(bytes([HEADER_RAND_INIT]))
