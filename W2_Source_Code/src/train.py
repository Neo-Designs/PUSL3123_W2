"""Train one configuration. The same code runs the baseline and every ablation.

    python src/train.py --config configs/baseline.json --seeds 42 43 44

Results go to outputs/runs/<name>_seed<seed>/. A finished run is reloaded, not repeated,
unless its configuration has changed.
"""
import argparse
import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import (CLASSES, OUT_DIR, ROOT, augment, clean_indices, load_development_data,
                  normalise)
from metrics import compute_metrics
from models import build_model, count_macs, count_parameters

# The baseline. A configuration file lists only what differs from these values, so the
# file itself documents the single change made by each ablation.
DEFAULTS = {
    "channels": [32, 64, 128], "convs_per_block": 1, "hidden": 256,
    "batch_norm": False, "dropout": 0.0, "global_pool": False,
    "epochs": 30, "batch_size": 64, "optimiser": "adam", "lr": 0.001, "weight_decay": 0.0,
    "schedule": "constant", "augment": False, "clean_data": False,
    "class_weights": False, "label_smoothing": 0.0,
}
DESCRIPTIVE = {"name", "label", "change"}
MAIN_SEED = 42
SEEDS = (42, 43, 44)


def load_config(path):
    user = json.loads(open(path).read())
    unknown = set(user) - set(DEFAULTS) - DESCRIPTIVE
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    return {**DEFAULTS, **user}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, x_uint8, mean, std, device, batch=512):
    """Class logits for a uint8 image tensor, with dropout off and batch norm fixed."""
    model.eval()
    return torch.cat([model(normalise(part.to(device), mean, std)).float().cpu()
                      for part in x_uint8.split(batch)])


@torch.no_grad()
def inference_ms(model, repeats=50):
    """Median CPU time for one face: the situation the webcam application faces."""
    model = copy.deepcopy(model).cpu().eval()
    x, times = torch.zeros(1, 1, 48, 48), []
    for _ in range(repeats + 5):
        t = time.perf_counter()
        model(x)
        times.append(1000 * (time.perf_counter() - t))
    return float(np.median(times[5:]))         # the first few calls include set-up costs


def make_optimiser(model, cfg):
    if cfg["optimiser"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimiser"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                               weight_decay=cfg["weight_decay"])
    raise ValueError(f"Unknown optimiser: {cfg['optimiser']}")


def run_dir(name, seed):
    return OUT_DIR / "runs" / f"{name}_seed{seed}"


def run(cfg, seed, data=None, verbose=True):
    """Train cfg with one seed and return its result dictionary."""
    folder = run_dir(cfg["name"], seed)
    settings = {k: v for k, v in cfg.items() if k in DEFAULTS}
    result_file = folder / "result.json"
    if result_file.exists():
        saved = json.loads(result_file.read_text())
        if saved["settings"] == settings:
            if verbose:
                print(f"{cfg['name']} seed {seed}: loaded saved result")
            return saved

    folder.mkdir(parents=True, exist_ok=True)
    data = data or load_development_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = data["mean"], data["std"]
    set_seed(seed)
    model = build_model(cfg).to(device)
    fit_x, fit_y = data["train_x"], data["train_y"]
    if cfg["clean_data"]:                      # validation images are never removed
        keep = clean_indices(fit_x, fit_y)
        fit_x, fit_y = fit_x[keep], fit_y[keep]
    train_x, train_y = fit_x.to(device), fit_y.to(device)
    val_y = data["val_y"]
    # A fixed sample of training images, as large as the validation set, for the learning curves
    sample = torch.randperm(len(data["train_y"]),
                            generator=torch.Generator().manual_seed(0))[:len(val_y)]
    sample_x, sample_y = data["train_x"][sample], data["train_y"][sample]

    weight = None
    if cfg["class_weights"]:                   # inverse frequency: N / (K * n_c)
        counts = torch.bincount(train_y, minlength=7).float()
        weight = counts.sum() / (7 * counts)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg["label_smoothing"])
    plain_loss = nn.CrossEntropyLoss()         # curves are comparable across runs
    optimiser = make_optimiser(model, cfg)
    scheduler = None
    if cfg["schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg["epochs"])

    # Mixed precision shortens GPU training. Every experiment uses it, so it is not a variable.
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    shuffler = torch.Generator().manual_seed(seed)
    history, best = [], {"f1": -1.0}
    started = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_x), generator=shuffler).to(device)
        loss_sum = torch.zeros((), device=device)
        seen = 0
        for idx in order.split(cfg["batch_size"]):
            if len(idx) < 2:                   # batch norm cannot train on a single image
                continue
            x, y = normalise(train_x[idx], mean, std), train_y[idx]
            if cfg["augment"]:
                x = augment(x)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            loss_sum += loss.detach() * len(idx)
            seen += len(idx)
        lr_used = optimiser.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()

        val_logits = predict(model, data["val_x"], mean, std, device)
        val = compute_metrics(val_y, val_logits.softmax(1))
        # Training curves use the same loss and evaluation mode as the validation curves. The
        # objective itself also contains augmentation, dropout, weights or smoothing.
        sample_logits = predict(model, sample_x, mean, std, device)
        history.append({"epoch": epoch, "lr": lr_used,
                        "objective": float(loss_sum) / seen,
                        "train_loss": float(plain_loss(sample_logits, sample_y)),
                        "train_acc": 100 * float((sample_logits.argmax(1) == sample_y).float().mean()),
                        "val_loss": float(plain_loss(val_logits, val_y)),
                        "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"],
                        "seconds": time.time() - t0})
        if val["macro_f1"] > best["f1"]:
            best = {"f1": val["macro_f1"], "epoch": epoch, "metrics": val, "logits": val_logits,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if not np.isfinite(history[-1]["objective"]):
            print(f"{cfg['name']} seed {seed}: training diverged at epoch {epoch} and was stopped")
            break
    train_seconds = time.time() - started

    # Accuracy on the clean training images, dropout off, gives a fair train-validation gap.
    # The final epoch is measured too, because picking the best epoch hides overfitting.
    def clean_train_accuracy():
        logits = predict(model, data["train_x"], mean, std, device)
        return 100 * float((logits.argmax(1) == data["train_y"]).float().mean())

    final_train = clean_train_accuracy()
    model.load_state_dict(best["state"])
    best_train = clean_train_accuracy()

    majority = 100 * float(torch.bincount(val_y).max()) / len(val_y)
    result = {
        "name": cfg["name"], "label": cfg.get("label", cfg["name"]), "seed": seed,
        "settings": settings, "best_epoch": best["epoch"], "val": best["metrics"],
        "train_acc_clean": best_train, "gap": best_train - best["metrics"]["accuracy"],
        "final_train_acc_clean": final_train, "final_val_acc": history[-1]["val_acc"],
        "final_gap": final_train - history[-1]["val_acc"],
        "diverged": not np.isfinite(history[-1]["objective"]),
        "failed_to_learn": best["metrics"]["accuracy"] < majority + 2,
        "params": count_parameters(model), "macs": count_macs(model),
        "cpu_inference_ms": inference_ms(model), "train_seconds": train_seconds,
        "training_images": len(train_y),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    np.savez_compressed(folder / "val_predictions.npz",
                        logits=best["logits"].numpy(), labels=val_y.numpy())
    torch.save({"state_dict": best["state"], "settings": settings, "mean": mean, "std": std,
                "classes": CLASSES, "seed": seed, "name": cfg["name"]}, folder / "best.pt")
    result_file.write_text(json.dumps(result, indent=1))     # written last: marks completion
    if verbose:
        note = "  ** did not learn **" if result["failed_to_learn"] else ""
        print(f"{cfg['name']} seed {seed}: val acc {best['metrics']['accuracy']:.2f}%, "
              f"macro-F1 {best['f1']:.4f} (epoch {best['epoch']}), "
              f"gap {result['gap']:.1f} pp, {train_seconds:.0f} s{note}")
    return result


def run_seeds(config_path, seeds=SEEDS, data=None):
    cfg = load_config(config_path)
    return [run(cfg, s, data) for s in seeds]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    from data import prepare_folders
    prepare_folders(ROOT)
    shared = load_development_data()
    for path in args.config:
        run_seeds(path, args.seeds, shared)
