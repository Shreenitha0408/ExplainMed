"""Train a binary pneumonia classifier on RSNA.

    python -m explainmed.train --config configs/densenet121.yaml [key=value ...]

Model selection uses validation AUROC only; the test split is never touched here.
Training resumes automatically from `<out_dir>/last.pt` if it exists.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .data import ChestXrayDataset, load_rsna_split
from .model import build_model
from .utils import device, load_config, save_json, seed_everything


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, dev: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(dev)).squeeze(1)).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg["seed"])
    dev = device()
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    tr_df, va_df = load_rsna_split(cfg["data_dir"], "train"), load_rsna_split(cfg["data_dir"], "val")
    img_dir = Path(cfg["data_dir"]) / "images"
    tr = ChestXrayDataset(tr_df, img_dir, cfg["img_size"], train=True)
    va = ChestXrayDataset(va_df, img_dir, cfg["img_size"], train=False)
    tl = DataLoader(tr, cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)
    vl = DataLoader(va, 64, shuffle=False, num_workers=cfg["num_workers"])

    torch.set_flush_denormal(True)  # denormal floats make CPU fine-tuning several times slower
    model = build_model(cfg["arch"], cfg["pretrained"]).to(dev).to(memory_format=torch.channels_last)
    frozen = [getattr(model.features, n) if hasattr(model, "features") else getattr(model, n)
              for n in cfg.get("freeze", [])]
    for mod in frozen:
        mod.requires_grad_(False)
    pos_weight = torch.tensor([(tr_df.label == 0).sum() / (tr_df.label == 1).sum()], device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["epochs"] * len(tl)
    warm = int(cfg["warmup_epochs"] * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))

    start_epoch, best_auc, history = 0, -1.0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best_auc, history = ck["epoch"] + 1, ck["best_auc"], ck["history"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed at epoch {start_epoch}, best val AUROC {best_auc:.4f}")

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        for mod in frozen:  # frozen blocks keep their ImageNet BatchNorm statistics
            mod.eval()
        t0, running = time.time(), 0.0
        for step, (x, y) in enumerate(tl):
            x = x.to(dev).contiguous(memory_format=torch.channels_last)
            loss = loss_fn(model(x).squeeze(1), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(tl)} loss {running / (step + 1):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        p, y = predict(model, vl, dev)
        auc = roc_auc_score(y, p)
        history.append({"epoch": epoch, "train_loss": running / len(tl), "val_auroc": auc, "seconds": time.time() - t0})
        print(f"== epoch {epoch}: train loss {running / len(tl):.4f}  val AUROC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_auroc": auc}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_auc": best_auc, "history": history, "rng": torch.get_rng_state()},
                   out / "last.pt")
        save_json({"config": cfg, "history": history, "best_val_auroc": best_auc}, out / "train_log.json")


if __name__ == "__main__":
    main()
