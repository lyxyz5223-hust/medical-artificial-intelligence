"""Training loop for PTB-XL five-label ECG classification.

Model selection uses the **validation** split only (macro AUROC, the metric the
task book lists first).  The test split is never loaded here -- ``evaluate.py``
is the only entry point that touches fold 10.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import (
    AugmentConfig,
    Normalizer,
    PTBXLDataset,
    SignalStore,
    build_signal_cache,
    build_splits,
    class_pos_weight,
    fit_normalizer,
    load_metadata,
    make_loader,
)
from .labels import LABEL_ORDER
from .losses import build_loss
from .metrics import aggregate_metrics
from .models import build_model, count_parameters
from .utils import (
    AverageMeter,
    TrainConfig,
    describe_environment,
    resolve_device,
    save_json,
    set_seed,
)


def predict_arrays(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run inference, returning ``(labels, probabilities)``."""
    model.eval()
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            probs.append(torch.sigmoid(logits).float().cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(targets, axis=0), np.concatenate(probs, axis=0)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    *,
    grad_clip: float = 0.0,
) -> float:
    """One pass over the training loader; returns the mean loss."""
    model.train()
    meter = AverageMeter()
    step_scheduler = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if step_scheduler:
            scheduler.step()

        meter.update(loss.item(), x.size(0))
    return meter.avg


def _build_scheduler(cfg: TrainConfig, optimizer, steps_per_epoch: int):
    if cfg.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.lr, epochs=cfg.epochs,
            steps_per_epoch=steps_per_epoch, pct_start=cfg.warmup_pct,
        )
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    return None


def run_training(cfg: TrainConfig) -> dict:
    """Full training run; returns a result summary dict."""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    table_dir = out_dir / "tables"
    for d in (ckpt_dir, log_dir, table_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[{cfg.experiment_id}] {cfg.name}: model={cfg.model} device={device}")

    # ---- data ------------------------------------------------------------
    bundle = load_metadata(
        cfg.data_root,
        drop_unlabelled=cfg.drop_unlabelled,
        cache_csv=out_dir / "cache" / "metadata.csv",
    )
    splits = build_splits(bundle.frame)
    print(
        f"      train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])} (test NOT loaded during training)"
    )

    signals = build_signal_cache(bundle, out_dir / "cache")
    store = SignalStore(signals)

    norm_path = out_dir / "norm_stats.json"
    normalizer = fit_normalizer(store, splits["train"], seed=cfg.seed)
    normalizer.save(norm_path)
    print(f"      normaliser fitted on train split only -> {norm_path.name}")

    aug = (
        AugmentConfig(
            time_shift=cfg.aug_time_shift,
            noise_std=(cfg.aug_noise_min, cfg.aug_noise_max),
            scale_range=(cfg.aug_scale_min, cfg.aug_scale_max),
            lead_dropout_p=cfg.aug_lead_dropout,
            enabled=cfg.use_augmentation,
        )
        if cfg.use_augmentation
        else None
    )

    train_ds = PTBXLDataset(store, bundle.labels, splits["train"], normalizer,
                            augment_cfg=aug, seed=cfg.seed)
    val_ds = PTBXLDataset(store, bundle.labels, splits["val"], normalizer,
                          augment_cfg=None, seed=cfg.seed)

    train_loader = make_loader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                               num_workers=cfg.num_workers, seed=cfg.seed, drop_last=True)
    val_loader = make_loader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                             num_workers=cfg.num_workers, seed=cfg.seed)

    # ---- model -----------------------------------------------------------
    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    n_params = count_parameters(model)
    print(f"      parameters: {n_params/1e6:.3f} M")

    pos_weight = None
    if cfg.use_pos_weight:
        pos_weight = class_pos_weight(bundle.labels[splits["train"]]).to(device)
        print(f"      pos_weight: {[round(v, 3) for v in pos_weight.tolist()]}")
    criterion = build_loss("bce", pos_weight=pos_weight,
                           label_smoothing=cfg.label_smoothing).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(cfg, optimizer, len(train_loader))

    # ---- loop ------------------------------------------------------------
    history: list[dict] = []
    best_score = -np.inf
    best_epoch = -1
    best_metrics = None
    epochs_no_improve = 0
    ckpt_path = ckpt_dir / f"{cfg.name}_best.pt"
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        t_epoch = time.time()
        if aug is not None:
            train_ds.set_epoch(epoch)

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device,
            grad_clip=cfg.grad_clip,
        )
        if cfg.scheduler == "cosine" and scheduler is not None:
            scheduler.step()

        y_val, p_val = predict_arrays(model, val_loader, device)
        vm = aggregate_metrics(y_val, p_val, 0.5)
        score = vm.macro_auroc if np.isfinite(vm.macro_auroc) else -np.inf

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_auroc": vm.macro_auroc,
            "val_macro_auprc": vm.macro_auprc,
            "val_micro_auroc": vm.micro_auroc,
            "val_macro_f1_at_0.5": vm.macro_f1,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t_epoch, 1),
        }
        history.append(record)
        print(
            f"      ep{epoch:02d}/{cfg.epochs} loss={train_loss:.4f} "
            f"val_mAUC={vm.macro_auroc:.4f} val_mAP={vm.macro_auprc:.4f} "
            f"val_mF1@.5={vm.macro_f1:.4f} ({record['seconds']}s)"
        )

        if score > best_score + 1e-6:
            best_score, best_epoch, best_metrics = score, epoch, vm
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.to_dict(),
                    "epoch": epoch,
                    "val_score": float(best_score),
                    "label_order": list(LABEL_ORDER),
                    "norm_stats": normalizer.to_dict(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stop_patience:
                print(f"      early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t_start
    save_json({"history": history, "best_epoch": best_epoch},
              log_dir / f"{cfg.name}_history.json")
    save_json(describe_environment(), log_dir / f"{cfg.name}_env.json")

    result = {
        "experiment_id": cfg.experiment_id,
        "name": cfg.name,
        "model": cfg.model,
        "use_pos_weight": cfg.use_pos_weight,
        "use_augmentation": cfg.use_augmentation,
        "label_smoothing": cfg.label_smoothing,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "epochs_run": len(history),
        "params_m": round(n_params / 1e6, 3),
        "best_epoch": best_epoch,
        "train_seconds": round(elapsed, 1),
        "val_macro_auroc": float(best_metrics.macro_auroc) if best_metrics else None,
        "val_macro_auprc": float(best_metrics.macro_auprc) if best_metrics else None,
        "val_macro_f1_at_0.5": float(best_metrics.macro_f1) if best_metrics else None,
        "val_micro_auroc": float(best_metrics.micro_auroc) if best_metrics else None,
        "checkpoint": str(ckpt_path),
        "splits": {k: int(v.size) for k, v in splits.items()},
    }
    save_json(result, table_dir / f"train_{cfg.name}.json")
    print(f"      done in {elapsed:.0f}s, best epoch {best_epoch} "
          f"(val mAUC {best_score:.4f})")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    for attr in ("epochs", "batch_size", "output_dir", "data_root", "device", "num_workers"):
        val = getattr(args, attr)
        if val is not None:
            setattr(cfg, attr, val)

    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
