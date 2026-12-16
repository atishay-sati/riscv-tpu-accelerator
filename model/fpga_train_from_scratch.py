"""
Standalone CLI Trainer for Basys 3 FPGA On-Chip Training From Scratch.

Sequence:
  1. Evaluates pre-trained model accuracy on held-out validation sketches (0xAA).
  2. Sends 0xCC to wipe all 104,448 weights to random [-15..+15] & zero biases.
  3. Evaluates Epoch 0 accuracy right after 0xCC (~1/N random chance proof!).
  4. Streams shuffled training sketches from quickdraw_data/*.npy over 0xBB
     across 8 epochs (default) with automatic LR preset decay:
       - First 35% of epochs : lr_preset = 1 (Fast Scratch LR)
       - Next  40% of epochs : lr_preset = 2 (Medium Scratch LR)
       - Final 25% of epochs : lr_preset = 0 (Gentle Polish LR)
  5. Evaluates held-out validation accuracy (0xAA) after every epoch!

Examples:
  # Run on real Basys 3 hardware over COM6 (default 8 epochs, 32 classes):
  python fpga_train_from_scratch.py --port COM6 --epochs 8 --samples-per-class 200

  # Test offline right now using the bit-exact INT8 FPGA hardware emulator:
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
    PreventWindowsSleep,
)


def select_lr_preset(epoch_idx_1based: int, total_epochs: int) -> int:
    """Automatic 3-stage learning-rate decay schedule."""
    if total_epochs <= 2:
        return 1 if epoch_idx_1based == 1 else 2
    progress = (epoch_idx_1based - 1) / float(total_epochs)
    if progress < 0.375:
        return 1  # Fast scratch LR (e.g. Epochs 1..3 of 8)
    if progress < 0.75:
        return 2  # Medium LR       (e.g. Epochs 4..6 of 8)
    return 0      # Gentle polish   (e.g. Epochs 7..8 of 8)


def load_quickdraw_subset(
    data_dir: Path,
    num_classes: int,
    train_per_class: int,
    val_per_class: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads unsigned [0..255] 28x28 pixel arrays directly matching the
    FPGA's adjusted input format (raw pixel 0..255 == q - (-128)).
    """
    rng = np.random.default_rng(seed)
    x_train_list, y_train_list = [], []
    x_val_list, y_val_list = [], []

    selected_classes = CLASSES[:num_classes]
    total_needed = train_per_class + val_per_class

    for cls_id, cls_name in enumerate(selected_classes):
        npy_path = data_dir / f"{cls_name}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npy_path}")

        # Memory-map so we don't load 3+ GB into RAM just for 200 samples!
        arr = np.load(npy_path, mmap_mode="r")
        indices = rng.choice(len(arr), size=total_needed, replace=False)
        picked = np.asarray(arr[indices], dtype=np.uint8).reshape(total_needed, IMAGE_SIZE)

        x_train_list.append(picked[:train_per_class])
        y_train_list.append(np.full(train_per_class, cls_id, dtype=np.int32))

        x_val_list.append(picked[train_per_class:])
        y_val_list.append(np.full(val_per_class, cls_id, dtype=np.int32))

    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    x_val = np.concatenate(x_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)
    return x_train, y_train, x_val, y_val


def evaluate_accuracy(
    tpu: FPGATPUTransport, x_eval: np.ndarray, y_eval: np.ndarray
) -> float:
    correct = 0
    for i in range(len(x_eval)):
        pred, _ = tpu.predict(x_eval[i])
        if pred == int(y_eval[i]):
            correct += 1
    return (100.0 * correct) / max(1, len(x_eval))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Basys 3 INT8 TPU from absolute zero (0xCC random init)."
    )
    parser.add_argument("--port", default=DEFAULT_SERIAL_PORT, help="Serial port (default: COM6)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE, help="UART baud rate")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs (default: 8)")
    parser.add_argument("--num-classes", type=int, default=32, help="Active classes 2..32 (default: 32)")
    parser.add_argument("--samples-per-class", type=int, default=200, help="Train images/class (default: 200)")
    parser.add_argument("--val-per-class", type=int, default=25, help="Validation images/class (default: 25)")
    parser.add_argument("--no-wipe", action="store_true", help="Fine-tune existing weights without 0xCC wipe")
    parser.add_argument("--simulate", action="store_true", help="Run on bit-exact offline FPGA emulator")
    args = parser.parse_args()

    if not (2 <= args.num_classes <= len(CLASSES)):
        raise ValueError(f"--num-classes must be between 2 and {len(CLASSES)}")

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "quickdraw_data"

    mode_str = "OFFLINE BIT-EXACT FPGA EMULATOR" if args.simulate else f"BASYS 3 HARDWARE ({args.port} @ {args.baud})"
    print("=" * 68)
    print("TPU ON-CHIP TRAINING FROM SCRATCH")
    print("=" * 68)
    print(f"Target Backend    : {mode_str}")
    print(f"Active Classes    : {args.num_classes} ({', '.join(CLASSES[:min(6, args.num_classes)])}...)")
    print(f"Train Set Size    : {args.num_classes * args.samples_per_class:,} ({args.samples_per_class}/class)")
    print(f"Validation Size   : {args.num_classes * args.val_per_class:,} ({args.val_per_class}/class)")
    print(f"Epochs            : {args.epochs}")
    print("=" * 68)

    x_train, y_train, x_val, y_val = load_quickdraw_subset(
        data_dir=data_dir,
        num_classes=args.num_classes,
        train_per_class=args.samples_per_class,
        val_per_class=args.val_per_class,
    )

    rng = np.random.default_rng(123)

    with PreventWindowsSleep(), FPGATPUTransport(
        port=args.port,
        baudrate=args.baud,
        simulate=args.simulate,
        base_dir=base_dir,
    ) as tpu:
        if not args.simulate:
            tpu._resync_uart()
        # 1. Pre-wipe accuracy check
        pre_acc = evaluate_accuracy(tpu, x_val, y_val)
        print(f"[Pre-Wipe Check] Pre-trained model validation accuracy : {pre_acc:6.2f}%")

        # 2. Wipe to blank-slate random weights (0xCC)
        if not args.no_wipe:
            _, wipe_ms = tpu.randomize_weights()
            post_wipe_acc = evaluate_accuracy(tpu, x_val, y_val)
            print(
                f"[0xCC Blank-Slate] Wiped & randomized 104,448 weights in {wipe_ms:.2f} ms -> "
                f"Epoch 0 accuracy: {post_wipe_acc:6.2f}% (random ~ {100.0/args.num_classes:.1f}%)"
            )

        print("-" * 68)

        # 3. Epoch training loop
        for ep in range(1, args.epochs + 1):
            lr_preset = select_lr_preset(ep, args.epochs)
            perm = rng.permutation(len(x_train))

            t_ep = time.perf_counter()
            post_step_hits = 0

            for idx in perm:
                pred_after, _ = tpu.train_sample(
                    x_train[idx], int(y_train[idx]), lr_preset=lr_preset
                )
                if pred_after == int(y_train[idx]):
                    post_step_hits += 1

            ep_sec = time.perf_counter() - t_ep
            rate = len(x_train) / max(1e-6, ep_sec)
            val_acc = evaluate_accuracy(tpu, x_val, y_val)
            online_acc = 100.0 * post_step_hits / len(x_train)

            print(
                f"Epoch {ep:2d}/{args.epochs} (lr_preset={lr_preset}) | "
                f"Post-step: {online_acc:6.2f}% | "
                f"Held-out Val Acc: {val_acc:6.2f}% | "
                f"{rate:6.1f} img/s ({ep_sec:.1f}s)"
            )

        print("=" * 68)
        print(f"TRAINING COMPLETE! Final Held-Out Validation Accuracy: {val_acc:.2f}%")
        print("=" * 68)


if __name__ == "__main__":
    main()
