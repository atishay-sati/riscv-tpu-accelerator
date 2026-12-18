"""
Shared High-Speed UART Link (2 MBaud + 8-Slot Ping-Pong Streaming +
CNN-Compatible 8-Byte Bitmask Compression) & Bit-Exact INT8 FPGA Emulator.

Supported Basys 3 UART Commands:
  - 0xAA + N raw bytes                     -> Predict (Dense)
  - 0xAD + (N/8) bitmask-compressed blocks -> Predict (8-Byte Bitmask Sparse)
  - 0xBB + param + N raw bytes             -> Interactive Train + Re-Infer
  - 0xAB + param + N raw bytes             -> Fast Bulk Train (Dense, Single-Forward)
  - 0xBD + param + (N/8) bitmask blocks    -> Fast Bulk Train (Sparse, Single-Forward)
  - 0xCC                                   -> Blank-Slate Randomize [-15..+15] & zero biases
"""

from __future__ import annotations

from collections import deque
import ctypes
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np

try:
    import serial
except ImportError:
    serial = None


# ============================================================
# CONSTANTS & CLASS LABELS
# ============================================================

DEFAULT_SERIAL_PORT = "COM6"
DEFAULT_BAUD_RATE = 3_000_000
MID_BAUD_RATE = 2_000_000
LEGACY_BAUD_RATE = 921_600
IMAGE_SIZE = 784
PING_PONG_WINDOW = 8

HEADER_PREDICT = 0xAA
HEADER_FAST_TRAIN_RAW = 0xAB
HEADER_PREDICT_SPARSE = 0xAD
HEADER_TRAIN = 0xBB
HEADER_FAST_TRAIN_SPARSE = 0xBD
HEADER_RAND_INIT = 0xCC

# Full 8-Preset Learning-Rate Ladder matching firmware/program.c:
#   preset -> (out_lr_shift, hid_lr_shift, err_shift)
LR_PRESETS = {
    1: (10, 11, 6),  # Rung 1: Fast scratch warmup
    2: (11, 12, 6),  # Rung 2: Strong feature learning
    0: (12, 13, 7),  # Rung 3: Default fine-tuning LR
    3: (13, 14, 7),  # Rung 4: Gentle polish
    4: (14, 15, 7),  # Rung 5: Fine polish (2x finer)
    5: (15, 16, 7),  # Rung 6: Ultra-fine (4x finer)
    6: (16, 17, 7),  # Rung 7: Micro-step (8x finer)
    7: (17, 18, 7),  # Rung 8: Final settle (16x finer)
}

CLASSES = [
    "apple", "tree", "banana", "strawberry", "cake",
    "bicycle", "airplane", "chair", "table", "clock",
    "house", "umbrella", "flower", "sun", "star", "cloud",
    "guitar", "mug", "eyeglasses", "ladder", "pencil",
    "candle", "rainbow", "lightning", "envelope", "scissors",
    "sailboat", "fork", "door", "mountain", "crown", "sword",
]

SOFTMAX_EXP_LUT = np.array([
    256, 217, 183, 155, 131, 111, 94, 80,
    67, 57, 48, 41, 35, 29, 25, 21,
    18, 15, 13, 11, 9, 8, 7, 6,
    5, 4, 3, 3, 2, 2, 2, 1,
], dtype=np.int32)

# Lookup table nudging exact header byte values by 1 LSB in raw dense mode
_RAW_SAFE_LUT = np.arange(256, dtype=np.uint8)
_RAW_SAFE_LUT[0xAA] = 0xA9
_RAW_SAFE_LUT[0xAB] = 0xAC
_RAW_SAFE_LUT[0xAD] = 0xAE
_RAW_SAFE_LUT[0xBB] = 0xBA
_RAW_SAFE_LUT[0xBD] = 0xBE
_RAW_SAFE_LUT[0xCC] = 0xCD


class PreventWindowsSleep:
    """Prevents Windows from sleeping or suspending USB during training runs."""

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
    """Maps header-colliding byte values to 1-LSB neighbors for raw dense transfers."""
    return _RAW_SAFE_LUT[u8].tobytes()


# ============================================================
# CNN-COMPATIBLE 8-BYTE BITMASK COMPRESSION / DECOMPRESSION
# ============================================================

def encode_bitmask_sparse(tensor_u8: np.ndarray) -> bytes:
    """
    Compresses any 1D/ND uint8 tensor (length divisible by 8, e.g., 784 MLP
    or 3072 32x32x3 CNN) into 8-byte bitmask blocks:
      [mask_byte, nonzero_0, nonzero_1, ...] per 8 elements.
    """
    flat = np.asarray(tensor_u8, dtype=np.uint8).reshape(-1)
    if len(flat) % 8 != 0:
        raise ValueError(f"Tensor length ({len(flat)}) must be divisible by 8.")

    blocks = flat.reshape(-1, 8)
    nz_flags = blocks != 0
    masks = np.packbits(nz_flags.astype(np.uint8), axis=1, bitorder="little").reshape(-1)

    # Fast single-allocation assembly
    total_nz = int(np.count_nonzero(nz_flags))
    out = bytearray(len(masks) + total_nz)
    pos = 0
    raw_mv = memoryview(flat)
    for b_idx, m in enumerate(masks):
        out[pos] = m
        pos += 1
        if m:
            base = b_idx << 3
            if m == 0xFF:
                out[pos : pos + 8] = raw_mv[base : base + 8]
                pos += 8
            else:
                for k in range(8):
                    if (m >> k) & 1:
                        out[pos] = flat[base + k]
                        pos += 1
    return bytes(out)


def decode_bitmask_sparse(encoded: bytes, payload_bytes: int = IMAGE_SIZE) -> np.ndarray:
    """Reference decoder matching uart_tpu_controller.sv bit-for-bit."""
    out = np.zeros(payload_bytes, dtype=np.uint8)
    pos = 0
    idx = 0
    while idx < payload_bytes:
        mask = encoded[pos]
        pos += 1
        for k in range(8):
            if idx >= payload_bytes:
                break
            if (mask >> k) & 1:
                out[idx] = encoded[pos]
                pos += 1
            idx += 1
    return out


def build_predict_packet(u8: np.ndarray, allow_sparse: bool = True) -> bytes:
    """Automatically selects 0xAD sparse bitmask or 0xAA raw dense (0% worst-case overhead)."""
    flat = np.asarray(u8, dtype=np.uint8).reshape(-1)
    if allow_sparse:
        comp = encode_bitmask_sparse(flat)
        if len(comp) < len(flat):
            return bytes([HEADER_PREDICT_SPARSE]) + comp
    return bytes([HEADER_PREDICT]) + _sanitize_uart_pixels(flat)


def build_fast_train_packet(
    u8: np.ndarray,
    param_byte: int,
    allow_sparse: bool = True,
) -> bytes:
    """Automatically selects 0xBD sparse fast-train or 0xAB raw fast-train."""
    flat = np.asarray(u8, dtype=np.uint8).reshape(-1)
    if allow_sparse:
        comp = encode_bitmask_sparse(flat)
        if len(comp) < len(flat):
            return bytes([HEADER_FAST_TRAIN_SPARSE, param_byte & 0xFF]) + comp
    return bytes([HEADER_FAST_TRAIN_RAW, param_byte & 0xFF]) + _sanitize_uart_pixels(flat)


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
    requantize_int8.sv, and tpu_training_controller.sv (with 22-bit
    Softmax divider).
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
            o_shift = np.full(32, -8, dtype=np.int64)
            out_zp = 0
        else:
            h_mult = self.hid_mult_orig
            h_shift = self.hid_shift_orig
            o_mult = self.out_mult_orig
            o_shift = self.out_shift_orig
            out_zp = 39

        acc_h = self.b_hid + (self.w_hid @ u_x.astype(np.int64))
        q_h = self._requantize_vec(acc_h, h_mult, h_shift, zero_point=-128, relu=True)
        u_h = (q_h + 128).astype(np.int32)

        acc_o = self.b_out + (self.w_out @ u_h.astype(np.int64))
        scores = self._requantize_vec(acc_o, o_mult, o_shift, zero_point=out_zp, relu=False)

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

    def _backprop_from_forward(
        self,
        u_x: np.ndarray,
        u_h: np.ndarray,
        scores: np.ndarray,
        target_class: int,
        lr_preset: int,
        l2_enable: bool = False,
    ) -> None:
        out_lr_shift, hid_lr_shift, err_shift = LR_PRESETS.get(lr_preset, LR_PRESETS[0])

        max_s = int(np.max(scores))
        diffs = max_s - scores
        exps = np.where(diffs < 32, SOFTMAX_EXP_LUT[np.minimum(diffs, 31)], 0)
        sum_exp = int(np.sum(exps))
        probs = np.minimum(((exps << 7) + (sum_exp >> 1)) // sum_exp, 127)

        delta_o = probs.astype(np.int32)
        delta_o[target_class] -= 127

        err_acc = self.w_out.T @ delta_o
        if err_shift > 0:
            half = 1 << (err_shift - 1)
            shifted = (err_acc + half) >> err_shift
        else:
            shifted = err_acc
        clipped_h = np.clip(shifted, -127, 127)
        delta_h = np.where(
            (u_h == 0) | ((u_h == 255) & (clipped_h < 0)), 0, clipped_h
        ).astype(np.int32)

        out_b_half = (1 << (out_lr_shift - 1)) if out_lr_shift > 14 else 0
        self.b_out = np.clip(
            self.b_out - (((delta_o.astype(np.int64) << 14) + out_b_half) >> out_lr_shift),
            -2147483648,
            2147483647,
        )
        grad_out = np.outer(delta_o, u_h)
        w_out_new = self._stochastic_weight_update(self.w_out, grad_out, out_lr_shift)
        if l2_enable and out_lr_shift <= 18:
            d_nz_o = np.repeat(np.any(delta_o.reshape(4, 8) != 0, axis=1), 8)
            a_nz_o = np.repeat(np.any(u_h.reshape(16, 8) != 0, axis=1), 8)
            l2_hit = (np.abs(self.w_out) > self.rng.integers(0, 1 << 19, size=self.w_out.shape)) & d_nz_o[:, None] & a_nz_o[None, :]
            w_out_new = np.clip(w_out_new - np.where(l2_hit, np.sign(self.w_out), 0), -128, 127).astype(np.int32)
        self.w_out = w_out_new

        hid_b_half = (1 << (hid_lr_shift - 1)) if hid_lr_shift > 14 else 0
        self.b_hid = np.clip(
            self.b_hid - (((delta_h.astype(np.int64) << 14) + hid_b_half) >> hid_lr_shift),
            -2147483648,
            2147483647,
        )
        grad_hid = np.outer(delta_h, u_x)
        w_hid_new = self._stochastic_weight_update(self.w_hid, grad_hid, hid_lr_shift)
        if l2_enable and hid_lr_shift <= 18:
            d_nz_h = np.repeat(np.any(delta_h.reshape(16, 8) != 0, axis=1), 8)
            a_nz_h = np.repeat(np.any(u_x.reshape(98, 8) != 0, axis=1), 8)
            l2_hit = (np.abs(self.w_hid) > self.rng.integers(0, 1 << 19, size=self.w_hid.shape)) & d_nz_h[:, None] & a_nz_h[None, :]
            w_hid_new = np.clip(w_hid_new - np.where(l2_hit, np.sign(self.w_hid), 0), -128, 127).astype(np.int32)
        self.w_hid = w_hid_new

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
        """0xAA / 0xAD: Forward inference."""
        _, _, pred = self._forward(fpga_pixels.reshape(IMAGE_SIZE))
        return pred

    def train_step(self, fpga_pixels: np.ndarray, target_class: int, lr_preset: int = 0) -> int:
        """0xBB: Forward -> Backprop -> Re-infer (returns post-step prediction)."""
        u_x = fpga_pixels.reshape(IMAGE_SIZE).astype(np.int32)
        u_h, scores, _ = self._forward(u_x)
        self._backprop_from_forward(u_x, u_h, scores, target_class, lr_preset)
        _, _, new_pred = self._forward(u_x)
        return new_pred

    def fast_train_step(self, fpga_pixels: np.ndarray, target_class: int, lr_preset: int = 0) -> int:
        """0xAB / 0xBD: Single-Forward -> Backprop (+ Hardware Stochastic L2 Decay)."""
        u_x = fpga_pixels.reshape(IMAGE_SIZE).astype(np.int32)
        u_h, scores, pre_pred = self._forward(u_x)
        self._backprop_from_forward(u_x, u_h, scores, target_class, lr_preset, l2_enable=True)
        return pre_pred


# ============================================================
# UNIFIED TRANSPORT (PIPELINED 2-MBAUD COM6 OR OFFLINE EMULATOR)
# ============================================================

class FPGATPUTransport:
    """
    Manages a persistent 2,000,000-baud UART connection to the Basys 3 FPGA
    with 8-slot Ping-Pong sliding-window streaming & 8-byte bitmask compression.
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
            try:
                self._ser.set_buffer_size(rx_size=65536, tx_size=65536)
            except Exception:
                pass
            time.sleep(0.05)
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
        """Flushes any partial raw or sparse packet state with 785 zero bytes."""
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

            self._resync_uart()

        raise TimeoutError(f"No response byte received from {self.port} after resync.")

    def predict(
        self, fpga_pixels: np.ndarray, allow_sparse: bool = True
    ) -> tuple[int, float]:
        """Single-image prediction (0xAD sparse or 0xAA dense)."""
        u8 = np.asarray(fpga_pixels, dtype=np.uint8).reshape(IMAGE_SIZE)
        if self.simulate:
            t0 = time.perf_counter()
            pred = self._sim.predict(u8)
            return pred, (time.perf_counter() - t0) * 1000.0
        return self._exchange(build_predict_packet(u8, allow_sparse=allow_sparse))

    def train_sample(
        self, fpga_pixels: np.ndarray, target_class: int, lr_preset: int = 0
    ) -> tuple[int, float]:
        """Interactive single-sketch fine-tune (0xBB: Forward -> Backprop -> Re-infer)."""
        u8 = np.asarray(fpga_pixels, dtype=np.uint8).reshape(IMAGE_SIZE)
        param_byte = ((int(lr_preset) & 0x07) << 5) | (int(target_class) & 0x1F)
        if self.simulate:
            t0 = time.perf_counter()
            pred = self._sim.train_step(u8, int(target_class) & 0x1F, int(lr_preset) & 0x07)
            return pred, (time.perf_counter() - t0) * 1000.0
        return self._exchange(
            bytes([HEADER_TRAIN, param_byte]) + _sanitize_uart_pixels(u8)
        )

    def randomize_weights(self) -> tuple[int, float]:
        """0xCC: 1-byte hardware blank-slate random init."""
        if self.simulate:
            t0 = time.perf_counter()
            ack = self._sim.randomize_weights()
            return ack, (time.perf_counter() - t0) * 1000.0
        return self._exchange(bytes([HEADER_RAND_INIT]))

    # ========================================================
    # HIGH-SPEED PIPELINED STREAMING (8-SLOT PING-PONG WINDOW)
    # ========================================================

    def predict_batch_pipelined(
        self,
        x_eval: np.ndarray,
        encoded_sparse: list[bytes] | None = None,
        allow_sparse: bool = True,
        window_size: int = PING_PONG_WINDOW,
    ) -> np.ndarray:
        """
        Streams an entire validation batch using up to `window_size` (8)
        overlapped packets in the FPGA's Ping-Pong Ring Buffer.
        """
        n = len(x_eval)
        preds = np.zeros(n, dtype=np.int32)
        if n == 0:
            return preds

        if self.simulate:
            for i in range(n):
                preds[i] = self._sim.predict(x_eval[i])
            return preds

        self.open()
        if self._ser.in_waiting:
            self._ser.reset_input_buffer()

        in_flight = 0
        recv_idx = 0
        win = max(1, min(PING_PONG_WINDOW, int(window_size)))

        for send_idx in range(n):
            if encoded_sparse is not None and allow_sparse:
                comp = encoded_sparse[send_idx]
                pkt = (
                    bytes([HEADER_PREDICT_SPARSE]) + comp
                    if len(comp) < IMAGE_SIZE
                    else bytes([HEADER_PREDICT]) + _sanitize_uart_pixels(x_eval[send_idx])
                )
            else:
                pkt = build_predict_packet(x_eval[send_idx], allow_sparse=allow_sparse)

            self._ser.write(pkt)
            in_flight += 1

            # Drain any already-arrived responses without blocking first
            avail = self._ser.in_waiting
            if avail > 0:
                to_read = min(avail, in_flight)
                chunk = self._ser.read(to_read)
                for b in chunk:
                    preds[recv_idx] = b & 0x1F
                    recv_idx += 1
                    in_flight -= 1

            # Enforce sliding-window cap so FPGA 8-slot FIFO never overflows
            while in_flight >= win:
                resp = self._ser.read(1)
                if len(resp) != 1:
                    raise TimeoutError(f"Pipelined predict timeout at item {recv_idx}/{n}.")
                preds[recv_idx] = resp[0] & 0x1F
                recv_idx += 1
                in_flight -= 1

        self._ser.flush()
        while in_flight > 0:
            chunk = self._ser.read(in_flight)
            if not chunk:
                raise TimeoutError(f"Pipelined predict drain timeout at {recv_idx}/{n}.")
            for b in chunk:
                preds[recv_idx] = b & 0x1F
                recv_idx += 1
                in_flight -= 1

        return preds

    def train_epoch_pipelined(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        perm: np.ndarray,
        lr_preset: int,
        encoded_sparse: list[bytes] | None = None,
        allow_sparse: bool = True,
        window_size: int = PING_PONG_WINDOW,
        stop_check: Callable[[], bool] | None = None,
        progress_cb: Callable[[int], None] | None = None,
    ) -> tuple[int, int, int]:
        """
        Streams a shuffled training epoch using Single-Forward Bulk Train
        (0xBD sparse / 0xAB dense) and an 8-slot Ping-Pong sliding window.

        Returns:
            (online_pre_step_hits, steps_completed, wire_bytes_sent)
        """
        n = len(perm)
        if n == 0:
            return 0, 0, 0

        if self.simulate:
            hits = 0
            wire_bytes = 0
            for step_i, idx in enumerate(perm, start=1):
                if stop_check is not None and stop_check():
                    return hits, step_i - 1, wire_bytes
                target = int(y_train[idx]) & 0x1F
                pred = self._sim.fast_train_step(x_train[idx], target, int(lr_preset) & 0x07)
                if pred == target:
                    hits += 1
                if encoded_sparse is not None and allow_sparse:
                    wire_bytes += min(2 + len(encoded_sparse[idx]), 2 + IMAGE_SIZE)
                else:
                    wire_bytes += 2 + IMAGE_SIZE
                if progress_cb is not None and (step_i % 400 == 0):
                    progress_cb(step_i)
            return hits, n, wire_bytes

        self.open()
        if self._ser.in_waiting:
            self._ser.reset_input_buffer()

        win = max(1, min(PING_PONG_WINDOW, int(window_size)))
        lr_bits = (int(lr_preset) & 0x07) << 5
        pending_targets: deque[int] = deque()
        hits = 0
        completed = 0
        wire_bytes = 0

        for step_i, idx in enumerate(perm, start=1):
            if stop_check is not None and stop_check():
                break

            target = int(y_train[idx]) & 0x1F
            param_byte = lr_bits | target

            if encoded_sparse is not None and allow_sparse:
                comp = encoded_sparse[idx]
                if len(comp) < IMAGE_SIZE:
                    pkt = bytes([HEADER_FAST_TRAIN_SPARSE, param_byte]) + comp
                else:
                    pkt = bytes([HEADER_FAST_TRAIN_RAW, param_byte]) + _sanitize_uart_pixels(x_train[idx])
            else:
                pkt = build_fast_train_packet(x_train[idx], param_byte, allow_sparse=allow_sparse)

            self._ser.write(pkt)
            wire_bytes += len(pkt)
            pending_targets.append(target)

            # Opportunistically harvest completed predictions already in OS RX buffer
            avail = self._ser.in_waiting
            if avail > 0:
                to_read = min(avail, len(pending_targets))
                chunk = self._ser.read(to_read)
                for b in chunk:
                    exp_t = pending_targets.popleft()
                    if (b & 0x1F) == exp_t:
                        hits += 1
                    completed += 1

            # Maintain sliding window <= 8 slots
            while len(pending_targets) >= win:
                resp = self._ser.read(1)
                if len(resp) != 1:
                    raise TimeoutError(
                        f"Pipelined train timeout at step {completed}/{n} on {self.port}."
                    )
                exp_t = pending_targets.popleft()
                if (resp[0] & 0x1F) == exp_t:
                    hits += 1
                completed += 1

            if progress_cb is not None and (step_i % 400 == 0):
                progress_cb(completed)

        self._ser.flush()
        while pending_targets:
            chunk = self._ser.read(len(pending_targets))
            if not chunk:
                raise TimeoutError(
                    f"Pipelined train drain timeout at step {completed}/{n} on {self.port}."
                )
            for b in chunk:
                exp_t = pending_targets.popleft()
                if (b & 0x1F) == exp_t:
                    hits += 1
                completed += 1

        return hits, completed, wire_bytes
