"""
High-Speed CLI Trainer for Basys 3 FPGA On-Chip Training From Scratch
(2 MBaud + 8-Slot Ping-Pong Streaming + CNN-Compatible 8-Byte Bitmask Sparse).

Examples:
  # Run on real Basys 3 hardware over COM6 @ 2,000,000 baud (~1.6 min for 8 epochs!):
  python fpga_train_from_scratch.py --port COM6 --baud 2000000 --epochs 8 --samples-per-class 200

  # Test offline using the bit-exact INT8 FPGA hardware emulator:
  python fpga_train_from_scratch.py --simulate --epochs 8 --samples-per-class 200
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np

from tpu_uart_link import (
    CLASSES,
    DEFAULT_BAUD_RATE,
    DEFAULT_SERIAL_PORT,
    FPGATPUTransport,
    IMAGE_SIZE,
    PING_PONG_WINDOW,
    PreventWindowsSleep,
    encode_bitmask_sparse,
)


def select_lr_preset(epoch_idx_1based: int, total_epochs: int) -> int:
    """
    Smooth 7-stage learning-rate decay schedule using the full 8-preset
    firmware ladder: 1 (10/11) -> 2 (11/12) -> 0 (12/13) -> 3 (13/14)
    -> 4 (14/15) -> 5 (15/16) -> 6 (16/17).
    """
    ladder = [1, 2, 0, 3, 4, 5, 6]
    if total_epochs <= 1:
        return 2
    progress = (epoch_idx_1based - 1) / float(total_epochs)
    if progress < 0.16:
        return 1
    if progress < 0.34:
        return 2
    if progress < 0.52:
        return 0
    if progress < 0.68:
        return 3
    if progress < 0.82:
        return 4
    if progress < 0.92:
        return 5
    return 6


def augment_shift_batch(
    x_batch: np.ndarray, rng: np.random.Generator, max_shift: int = 1
) -> np.ndarray:
    """
    Fast vectorized zero-padded +/-1 px translation augmentation on 28x28
    sketches (~2 ms per 6,400 images). Improves translation robustness!
    """
    if max_shift <= 0 or len(x_batch) == 0:
        return x_batch
    imgs = x_batch.reshape(-1, 28, 28)
    out = np.empty_like(imgs)
    dy_choices = rng.integers(-max_shift, max_shift + 1, size=len(imgs))
    dx_choices = rng.integers(-max_shift, max_shift + 1, size=len(imgs))

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            sel = (dy_choices == dy) & (dx_choices == dx)
            if not np.any(sel):
                continue
            if dy == 0 and dx == 0:
                out[sel] = imgs[sel]
                continue
            canvas = np.zeros((int(np.sum(sel)), 28, 28), dtype=np.uint8)
            sy0, sy1 = max(0, -dy), min(28, 28 - dy)
            dy0, dy1 = max(0, dy), min(28, 28 + dy)
            sx0, sx1 = max(0, -dx), min(28, 28 - dx)
            dx0, dx1 = max(0, dx), min(28, 28 + dx)
            canvas[:, dy0:dy1, dx0:dx1] = imgs[sel, sy0:sy1, sx0:sx1]
            out[sel] = canvas
    return out.reshape(-1, IMAGE_SIZE)


def load_quickdraw_epoch_slice(
    data_dir: Path,
    num_classes: int,
    samples_per_class: int,
    epoch_idx_0based: int,
    max_train_pool: int = 8000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Streams a fresh, non-overlapping slice of training sketches from
    [0 .. max_train_pool) each epoch (keeping [9000..) strictly disjoint
    for held-out validation) to prevent small-subset memorization!
    """
    x_list, y_list = [], []
    start = (epoch_idx_0based * samples_per_class) % max(samples_per_class, max_train_pool - samples_per_class)
    for cls_id, cls_name in enumerate(CLASSES[:num_classes]):
        arr = np.load(data_dir / f"{cls_name}.npy", mmap_mode="r")
        limit = min(len(arr) - 100, max_train_pool)
        s = (epoch_idx_0based * samples_per_class) % max(1, limit - samples_per_class)
        picked = np.asarray(arr[s : s + samples_per_class], dtype=np.uint8).reshape(
            samples_per_class, IMAGE_SIZE
        )
        x_list.append(picked)
        y_list.append(np.full(samples_per_class, cls_id, dtype=np.int32))
    return np.concatenate(x_list, axis=0), np.concatenate(y_list, axis=0)


def load_quickdraw_subset(
    data_dir: Path,
    num_classes: int,
    train_per_class: int,
    val_per_class: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train_list, y_train_list = [], []
    x_val_list, y_val_list = [], []

    selected_classes = CLASSES[:num_classes]
    total_needed = train_per_class + val_per_class

    for cls_id, cls_name in enumerate(selected_classes):
        npy_path = data_dir / f"{cls_name}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npy_path}")

        arr = np.load(npy_path, mmap_mode="r")
        # Keep held-out validation strictly at the tail [len-val .. len)
        # so fresh epoch slices from [0 .. 8000) never overlap validation!
        val_start = max(train_per_class, len(arr) - val_per_class)
        train_slice = np.asarray(arr[:train_per_class], dtype=np.uint8).reshape(
            train_per_class, IMAGE_SIZE
        )
        val_slice = np.asarray(arr[val_start : val_start + val_per_class], dtype=np.uint8).reshape(
            val_per_class, IMAGE_SIZE
        )

        x_train_list.append(train_slice)
        y_train_list.append(np.full(train_per_class, cls_id, dtype=np.int32))

        x_val_list.append(val_slice)
        y_val_list.append(np.full(val_per_class, cls_id, dtype=np.int32))

    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    x_val = np.concatenate(x_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)
    return x_train, y_train, x_val, y_val


def evaluate_accuracy(
    tpu: FPGATPUTransport,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    encoded_sparse: list[bytes] | None = None,
    allow_sparse: bool = True,
    window_size: int = PING_PONG_WINDOW,
) -> float:
    preds = tpu.predict_batch_pipelined(
        x_eval,
        encoded_sparse=encoded_sparse,
        allow_sparse=allow_sparse,
        window_size=window_size,
    )
    correct = int(np.sum(preds == y_eval))
    return (100.0 * correct) / max(1, len(y_eval))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-speed Basys 3 INT8 TPU trainer (Ping-Pong + 2 MBaud + Bitmask Sparse)."
    )
    parser.add_argument("--port", default=DEFAULT_SERIAL_PORT, help="Serial port (default: COM6)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE, help="UART baud (default: 2000000)")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs (default: 8)")
    parser.add_argument("--num-classes", type=int, default=32, help="Active classes 2..32 (default: 32)")
    parser.add_argument("--samples-per-class", type=int, default=200, help="Train images/class (default: 200)")
    parser.add_argument("--val-per-class", type=int, default=25, help="Validation images/class (default: 25)")
    parser.add_argument("--window", type=int, default=PING_PONG_WINDOW, help="Ping-pong window 1..8 (default: 8)")
    parser.add_argument("--repeat-subset", action="store_true", help="Repeat the exact same subset each epoch instead of streaming fresh sketches")
    parser.add_argument("--no-augment", action="store_true", help="Disable +/-1px shift augmentation")
    parser.add_argument("--no-sparse", action="store_true", help="Disable 8-byte bitmask sparse compression")
    parser.add_argument("--no-wipe", action="store_true", help="Fine-tune existing weights without 0xCC wipe")
    parser.add_argument("--simulate", action="store_true", help="Run on bit-exact offline FPGA emulator")
    args = parser.parse_args()

    if not (2 <= args.num_classes <= len(CLASSES)):
        raise ValueError(f"--num-classes must be between 2 and {len(CLASSES)}")

    allow_sparse = not args.no_sparse
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "quickdraw_data"

    x_train, y_train, x_val, y_val = load_quickdraw_subset(
        data_dir=data_dir,
        num_classes=args.num_classes,
        train_per_class=args.samples_per_class,
        val_per_class=args.val_per_class,
    )

    train_sparse = [encode_bitmask_sparse(x) for x in x_train] if allow_sparse else None
    val_sparse = [encode_bitmask_sparse(x) for x in x_val] if allow_sparse else None
    avg_bytes = (
        float(np.mean([min(len(b), IMAGE_SIZE) for b in train_sparse]))
        if train_sparse is not None
        else float(IMAGE_SIZE)
    )

    mode_str = (
        "OFFLINE BIT-EXACT FPGA EMULATOR"
        if args.simulate
        else f"BASYS 3 HARDWARE ({args.port} @ {args.baud:,} baud, window={args.window})"
    )
    print("=" * 72)
    print("HIGH-SPEED TPU ON-CHIP TRAINING FROM SCRATCH")
    print("=" * 72)
    print(f"Target Backend    : {mode_str}")
    print(f"Active Classes    : {args.num_classes} ({', '.join(CLASSES[:min(6, args.num_classes)])}...)")
    print(f"Train / Val Size  : {len(x_train):,} train / {len(x_val):,} held-out val")
    print(
        f"UART Payload Avg  : {avg_bytes:.1f} B / {IMAGE_SIZE} B "
        f"({IMAGE_SIZE / max(1.0, avg_bytes):.2f}x compression)"
    )
    print("=" * 72)

    rng = np.random.default_rng(123)

    with PreventWindowsSleep(), FPGATPUTransport(
        port=args.port,
        baudrate=args.baud,
        simulate=args.simulate,
        base_dir=base_dir,
    ) as tpu:
        if not args.simulate:
            tpu._resync_uart()

        pre_acc = evaluate_accuracy(
            tpu, x_val, y_val, encoded_sparse=val_sparse,
            allow_sparse=allow_sparse, window_size=args.window,
        )
        print(f"[Pre-Wipe Check] Validation accuracy : {pre_acc:6.2f}%")

        if not args.no_wipe:
            _, wipe_ms = tpu.randomize_weights()
            post_wipe_acc = evaluate_accuracy(
                tpu, x_val, y_val, encoded_sparse=val_sparse,
                allow_sparse=allow_sparse, window_size=args.window,
            )
            print(
                f"[0xCC Blank-Slate] Wiped 104,448 weights in {wipe_ms:.2f} ms -> "
                f"Epoch 0 accuracy: {post_wipe_acc:6.2f}% (random ~ {100.0/args.num_classes:.1f}%)"
            )

        print("-" * 72)

        t_total = time.perf_counter()
        val_acc = pre_acc

        for ep in range(1, args.epochs + 1):
            lr_preset = select_lr_preset(ep, args.epochs)
            if not args.repeat_subset and ep > 1:
                x_ep, y_train = load_quickdraw_epoch_slice(
                    data_dir=data_dir,
                    num_classes=args.num_classes,
                    samples_per_class=args.samples_per_class,
                    epoch_idx_0based=ep - 1,
                )
            else:
                x_ep = x_train

            # Apply +/-1px translation jitter on early/mid epochs; keep final
            # micro-polish epochs (preset >= 5) unshifted for crisp alignment!
            if not args.no_augment and lr_preset not in (5, 6, 7):
                x_ep_used = augment_shift_batch(x_ep, rng, max_shift=1)
            else:
                x_ep_used = x_ep

            train_sparse_ep = (
                [encode_bitmask_sparse(x) for x in x_ep_used] if allow_sparse else None
            )
            perm = rng.permutation(len(x_ep_used))

            t_ep = time.perf_counter()
            online_hits, done_n, _ = tpu.train_epoch_pipelined(
                x_train=x_ep_used,
                y_train=y_train,
                perm=perm,
                lr_preset=lr_preset,
                encoded_sparse=train_sparse_ep,
                allow_sparse=allow_sparse,
                window_size=args.window,
            )
            ep_sec = time.perf_counter() - t_ep

            val_acc = evaluate_accuracy(
                tpu, x_val, y_val, encoded_sparse=val_sparse,
                allow_sparse=allow_sparse, window_size=args.window,
            )
            rate = done_n / max(1e-6, ep_sec)
            online_acc = 100.0 * online_hits / max(1, done_n)

            print(
                f"Epoch {ep:2d}/{args.epochs} (LR={lr_preset}) | "
                f"Online Acc: {online_acc:6.2f}% | "
                f"Held-out Val Acc: {val_acc:6.2f}% | "
                f"{rate:6.1f} img/s ({ep_sec:.1f}s)"
            )

        total_sec = time.perf_counter() - t_total
        print("=" * 72)
        print(
            f"TRAINING COMPLETE in {total_sec:.1f}s! "
            f"Final Held-Out Validation Accuracy: {val_acc:.2f}%"
        )
        print("=" * 72)


if __name__ == "__main__":
    main()
