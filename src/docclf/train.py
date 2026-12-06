"""Training loop shared by all deep models.

- AdamW optimiser with a cosine learning-rate schedule (one step per epoch).
- Mixed precision (AMP) on CUDA GPUs only: faster on Colab's T4, and a no-op on CPU.
- Early stopping on validation macro-F1 (the headline metric), with `patience` epochs of tolerance.
- Colab-proof: after every epoch the full state goes to `last.pt` (on Drive), and a restarted call to
  `train_model` resumes from it instead of starting over.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from .config import SEED


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 0.05
    patience: int = 3          # stop after this many epochs without a better validation macro-F1
    amp: bool = True           # mixed precision, used only on CUDA
    seed: int = SEED


@dataclass
class TrainResult:
    best_epoch: int
    best_val_macro_f1: float | None    # None when trained without a validation set (few-shot)
    history: list[dict]
    seconds: float                     # total training time, summed over resumed sessions


def _atomic_save(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename over `path`.

    A Colab disconnect during a ~1 GB write to Drive then leaves the previous checkpoint intact instead of a
    truncated file that resume cannot read (the rename itself is atomic).
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader. Returns (softmax probabilities (N, C), true labels (N,))."""
    device = torch.device(device)
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with _autocast(device, True):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(probs), np.concatenate(labels)


def load_best(model: nn.Module, run_dir: Path) -> nn.Module:
    """Load the weights saved in `run_dir/best.pt` into `model` (on CPU; move it afterwards)."""
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return model


def train_model(model: nn.Module, train_loader, val_loader, cfg: TrainConfig, run_dir: Path,
                device) -> TrainResult:
    """Train `model`, writing `history.json`, `last.pt` and `best.pt` to `run_dir`.

    With `val_loader=None` (few-shot fine-tuning) the model trains exactly `cfg.epochs` epochs and the final
    weights are saved as `best.pt`.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    torch.manual_seed(cfg.seed)
    model.to(device)

    use_amp = cfg.amp and device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss()

    # State that survives a restart.
    start_epoch, history = 1, []
    best_f1, best_epoch, bad_epochs, done = -1.0, 0, 0, False

    last_path = run_dir / "last.pt"
    ckpt = None
    if last_path.exists():
        try:
            ckpt = torch.load(last_path, map_location=device)
        except Exception as e:   # a file torn by a disconnect (only possible for files saved before atomic writes)
            print(f"WARNING: cannot read {last_path} ({type(e).__name__}); training {run_dir.name} from scratch")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        best_f1, best_epoch, bad_epochs, done = ckpt["best_f1"], ckpt["best_epoch"], ckpt["bad_epochs"], \
            ckpt["done"]
        start_epoch = ckpt["epoch"] + 1
        print(f"resuming {run_dir.name} after epoch {ckpt['epoch']}" + (" (already finished)" if done else ""))

    for epoch in range(start_epoch, cfg.epochs + 1):
        if done:
            break
        t0 = time.time()

        # ---- one pass over the training data
        model.train()
        total_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), torch.as_tensor(y).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            n_seen += len(y)
        scheduler.step()

        # ---- validation (macro-F1 decides the best epoch and early stopping)
        row = {"epoch": epoch, "train_loss": total_loss / max(n_seen, 1), "val_macro_f1": None,
               "val_accuracy": None}
        improved = False
        if val_loader is not None:
            probs, labels = predict(model, val_loader, device)
            pred = probs.argmax(1)
            row["val_macro_f1"] = float(f1_score(labels, pred, average="macro"))
            row["val_accuracy"] = float(accuracy_score(labels, pred))
            if row["val_macro_f1"] > best_f1:
                best_f1, best_epoch, bad_epochs, improved = row["val_macro_f1"], epoch, 0, True
            else:
                bad_epochs += 1
            done = bad_epochs >= cfg.patience or epoch == cfg.epochs
        else:
            best_epoch, improved = epoch, epoch == cfg.epochs     # no validation: keep the final weights
            done = epoch == cfg.epochs
        row["seconds"] = time.time() - t0
        history.append(row)

        if improved:
            _atomic_save(model.state_dict(), run_dir / "best.pt")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "best_f1": best_f1, "best_epoch": best_epoch,
                    "bad_epochs": bad_epochs, "done": done}, last_path)
        f1_txt = "" if row["val_macro_f1"] is None else \
            f"  val macro-F1 {row['val_macro_f1']:.4f}  val acc {row['val_accuracy']:.4f}"
        print(f"epoch {epoch:2d}  loss {row['train_loss']:.4f}{f1_txt}  ({row['seconds']:.0f}s)"
              + ("  *" if improved and val_loader is not None else ""))
        if done and epoch < cfg.epochs:
            print(f"early stopping: no improvement for {cfg.patience} epochs")

    return TrainResult(best_epoch=best_epoch,
                       best_val_macro_f1=best_f1 if val_loader is not None and best_f1 >= 0 else None,
                       history=history, seconds=float(sum(h["seconds"] for h in history)))
