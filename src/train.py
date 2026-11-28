"""Train a plant disease classifier with transfer learning.

Usage (Colab with GPU recommended):
    python -m src.train                          # EfficientNet-B0, default settings
    python -m src.train --arch resnet18
    python -m src.train --subset 3000 --epochs-head 1 --epochs-finetune 1   # quick test

Two phases:
  1. Freeze the pre-trained backbone, train only the new last layer.
  2. Unfreeze everything and fine-tune with a 10x smaller learning rate.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.data import load_plantvillage, make_loaders, pretty_name
from src.model import ARCHS, build_model, set_backbone_trainable

OUT = Path(__file__).resolve().parent.parent / "models"


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1 if train else 0.0)
    total, correct, loss_sum = 0, 0, 0.0
    preds, labels = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            p = out.argmax(1)
            total += y.size(0)
            correct += (p == y).sum().item()
            loss_sum += loss.item() * y.size(0)
            preds.append(p.cpu())
            labels.append(y.cpu())
    return loss_sum / total, correct / total, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def fit(model, train_dl, val_dl, device, epochs, lr, history, phase):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, *_ = run_epoch(model, train_dl, device, opt, scaler)
        va_loss, va_acc, *_ = run_epoch(model, val_dl, device)
        sched.step()
        history.append({"phase": phase, "epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        print(f"[{phase}] epoch {ep}/{epochs}  train acc {tr_acc:.4f}  "
              f"val acc {va_acc:.4f}  val loss {va_loss:.4f}  ({time.time() - t0:.0f}s)")
        if va_acc > best_acc:   # keep the best epoch, not the last one
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_acc


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = range(1, len(history) + 1)
    for key, a in (("acc", ax[0]), ("loss", ax[1])):
        a.plot(x, [h[f"train_{key}"] for h in history], "o-", label="train")
        a.plot(x, [h[f"val_{key}"] for h in history], "o-", label="validation")
        a.set_title(key); a.set_xlabel("epoch (head, then fine-tune)"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_confusion(cm, names, path):
    cm_norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.imshow(cm_norm, cmap="Greens")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (row-normalised)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(argv=None, dataset=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    ap.add_argument("--epochs-head", type=int, default=2)
    ap.add_argument("--epochs-finetune", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--subset", type=int, default=None, help="use only N training images")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("No GPU found: this will be slow. Use Google Colab (Runtime > Change runtime type > T4 GPU).")

    ds = dataset if dataset is not None else load_plantvillage()
    train_dl, val_dl, test_dl, raw_names = make_loaders(
        ds, args.batch_size, subset=args.subset, num_workers=args.workers)
    names = [pretty_name(n) for n in raw_names]
    print(f"{len(names)} classes | train {len(train_dl.dataset)} | "
          f"val {len(val_dl.dataset)} | test {len(test_dl.dataset)}")

    model = build_model(args.arch, len(names), pretrained=not args.no_pretrained).to(device)
    history = []
    set_backbone_trainable(model, False)
    fit(model, train_dl, val_dl, device, args.epochs_head, args.lr, history, "head")
    set_backbone_trainable(model, True)
    best_val = fit(model, train_dl, val_dl, device, args.epochs_finetune, args.lr / 10, history, "finetune")

    _, test_acc, pred, true = run_epoch(model, test_dl, device)
    labels = list(range(len(names)))
    report = classification_report(true, pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    per_class = {n: round(report[n]["f1-score"], 4) for n in names}
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:5]
    cm = confusion_matrix(true, pred, labels=labels)
    np.fill_diagonal(cm_off := cm.copy(), 0)
    confused = [(names[i], names[j], int(cm_off[i, j]))
                for i, j in zip(*np.unravel_index(np.argsort(cm_off, None)[::-1][:5], cm.shape))
                if cm_off[i, j] > 0]

    metrics = {
        "arch": args.arch,
        "train_images": len(train_dl.dataset),
        "test_images": len(test_dl.dataset),
        "best_val_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_F1": round(f1_score(true, pred, average="macro"), 4),
        "worst_5_classes_F1": worst,
        "most_confused_pairs [true, predicted, count]": confused,
    }
    print(json.dumps(metrics, indent=2))

    OUT.mkdir(exist_ok=True)
    torch.save({"arch": args.arch, "class_names": names, "state_dict": model.state_dict()},
               OUT / "plant_disease_model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, OUT / "training_curves.png")
    plot_confusion(cm, names, OUT / "confusion_matrix.png")
    print(f"Saved model, metrics and plots to {OUT}")


if __name__ == "__main__":
    main()
