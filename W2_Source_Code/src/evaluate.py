"""Test-set evaluation of a trained run, and the ablation summary table.

    python src/evaluate.py --run baseline

The test set is used only for the baseline and for the final model. Both are fixed before
this script is run. Results are saved, and a second call reloads them.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from data import OUT_DIR, ROOT, image_hashes, load_split_images, prepare_folders
from metrics import compute_metrics
from models import build_model
from train import SEEDS, predict, run_dir


def load_checkpoint(name, seed, device="cpu"):
    path = run_dir(name, seed) / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: train '{name}' with seed {seed} first.")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["settings"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def evaluate_on_test(name, seeds=SEEDS):
    """Metrics on the full test folder, and again without images that also occur in train."""
    todo = [s for s in seeds if not (run_dir(name, s) / "test_metrics.json").exists()]
    if todo:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x, y, _ = load_split_images("test")
        seen = set(image_hashes(load_split_images("train")[0]))
        unseen = np.array([h not in seen for h in image_hashes(x)])
        for s in todo:
            model, ckpt = load_checkpoint(name, s, device)
            logits = predict(model, x, ckpt["mean"], ckpt["std"], device)
            probs = logits.softmax(1).numpy()
            metrics = compute_metrics(y, probs)
            metrics["unseen_images_only"] = {
                k: v for k, v in compute_metrics(y.numpy()[unseen], probs[unseen]).items()
                if k in ("n", "accuracy", "macro_f1")}
            np.savez_compressed(run_dir(name, s) / "test_predictions.npz",
                                logits=logits.numpy(), labels=y.numpy())
            (run_dir(name, s) / "test_metrics.json").write_text(json.dumps(metrics, indent=1))
    return {s: json.loads((run_dir(name, s) / "test_metrics.json").read_text()) for s in seeds}


def collect_results():
    """One row per finished run, on validation data."""
    rows = []
    for path in sorted((OUT_DIR / "runs").glob("*/result.json")):
        r = json.loads(path.read_text())
        rows.append({"name": r["name"], "label": r["label"], "seed": r["seed"],
                     "val_acc": r["val"]["accuracy"], "val_macro_f1": r["val"]["macro_f1"],
                     **{f"f1_{c}": m["f1"] for c, m in r["val"]["per_class"].items()},
                     "recall_disgust": r["val"]["per_class"]["disgust"]["recall"],
                     "recall_fear": r["val"]["per_class"]["fear"]["recall"],
                     "gap": r["gap"], "final_gap": r["final_gap"], "best_epoch": r["best_epoch"],
                     "params": r["params"], "macs_million": r["macs"] / 1e6,
                     "cpu_ms_per_face": r["cpu_inference_ms"], "train_seconds": r["train_seconds"],
                     "failed_to_learn": r["failed_to_learn"]})
    return pd.DataFrame(rows)


def ablation_table(results, order):
    """Mean and standard deviation over seeds, with each change measured against the baseline.

    `reliable` applies the rule fixed before the experiments: the mean macro-F1 must differ
    from the baseline by more than twice the pooled seed standard deviation.
    """
    results = results[results["name"].isin(order)]
    keep = ["val_acc", "val_macro_f1", "recall_disgust", "recall_fear", "gap", "final_gap"]
    mean = results.groupby("name")[keep].mean()
    sd = results.groupby("name")[keep].std(ddof=1)
    present = [n for n in order if n in mean.index]
    first = results.drop_duplicates("name").set_index("name")
    table = pd.DataFrame({"strategy": first["label"]}).loc[present]
    for k in keep:
        table[k], table[k + "_sd"] = mean[k], sd[k]
    table["delta_macro_f1"] = mean["val_macro_f1"] - mean.loc["baseline", "val_macro_f1"]
    pooled = np.sqrt((sd["val_macro_f1"] ** 2 + sd.loc["baseline", "val_macro_f1"] ** 2) / 2).loc[present]
    table["reliable"] = table["delta_macro_f1"].abs() > 2 * pooled
    for k in ("params", "macs_million", "cpu_ms_per_face"):
        table[k] = first[k]
    table["train_seconds"] = results.groupby("name")["train_seconds"].mean()
    table["seeds"] = results.groupby("name")["seed"].count()
    table["failed_seeds"] = results.groupby("name")["failed_to_learn"].sum()
    table.loc["baseline", "reliable"] = False
    return table.loc[present]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    prepare_folders(ROOT)
    for seed, m in evaluate_on_test(args.run, args.seeds).items():
        print(f"seed {seed}: accuracy {m['accuracy']:.2f}% "
              f"[{m['accuracy_ci_low']:.2f}, {m['accuracy_ci_high']:.2f}], "
              f"macro-F1 {m['macro_f1']:.4f}, top-2 {m['top2_accuracy']:.2f}%")
