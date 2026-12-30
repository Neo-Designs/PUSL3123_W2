"""Build the final model from the ablation results, using validation data only.

The rules were fixed before any result was seen:

1. Start from the baseline and try the strategies in the order of their individual gain.
2. Leave out a strategy that made the baseline reliably worse. The deeper and wider networks
   are always tried, because added capacity may only pay off once regularisation is in place.
3. Keep a strategy when mean macro-F1 over the seeds rises by more than one pooled seed
   standard deviation. Otherwise the previous configuration stays.
4. Then try label smoothing, and longer training with augmentation. Augmented data takes
   longer to fit, so 30 epochs may understate its value.
"""
import json
import shutil

import numpy as np
import pandas as pd

from data import OUT_DIR, ROOT
from train import DEFAULTS, MAIN_SEED, SEEDS, load_config, run, run_dir

ALWAYS_TRIED = ("s9_deeper", "s10_wider")


def changes_of(name):
    """Settings in a configuration file that differ from the baseline."""
    text = json.loads((ROOT / "configs" / f"{name}.json").read_text())
    return {k: v for k, v in text.items() if k not in ("name", "label", "change")}


def score(cfg, data, seeds):
    f1 = [run(cfg, s, data)["val"]["macro_f1"] for s in seeds]
    return float(np.mean(f1)), float(np.std(f1, ddof=1))


def is_better(new, old):
    pooled = np.sqrt((new[1] ** 2 + old[1] ** 2) / 2)
    return bool(new[0] - old[0] > pooled)


def build_final_model(ablation, data, seeds=SEEDS):
    """Run the procedure above. Returns the step table and the name of the chosen run."""
    current = load_config(ROOT / "configs" / "baseline.json")
    best = score(current, data, seeds)
    steps = [{"step": "Baseline", "run": "baseline", "macro_f1": best[0], "macro_f1_sd": best[1],
              "kept": True}]

    ranked = ablation.drop(index="baseline").sort_values("delta_macro_f1", ascending=False)
    harmful = ranked["reliable"].astype(bool) & (ranked["delta_macro_f1"] < 0)
    ranked = ranked[~harmful | ranked.index.isin(ALWAYS_TRIED)]
    trials = [(f"+ {ranked.loc[n, 'strategy']}", n, changes_of(n)) for n in ranked.index]
    trials += [("+ Label smoothing", "label_smoothing", {"label_smoothing": 0.1}),
               ("+ 60 epochs with augmentation", "long_augmented", {"epochs": 60, "augment": True})]

    for i, (label, short, change) in enumerate(trials, 1):
        # On top of the bare baseline, a strategy is the ablation run that already exists
        existing = current["name"] == "baseline" and short in ablation.index
        name = short if existing else f"step{i}_{short}"
        trial = {**current, **change, "name": name, "label": label}
        result = score(trial, data, seeds)
        kept = is_better(result, best)
        steps.append({"step": label, "run": trial["name"], "macro_f1": result[0],
                      "macro_f1_sd": result[1], "kept": kept})
        print(f"{label}: {result[0]:.4f} against {best[0]:.4f} -> {'kept' if kept else 'rejected'}")
        if kept:
            current, best = trial, result

    table = pd.DataFrame(steps)
    table.to_csv(OUT_DIR / "final_steps.csv", index=False)
    (OUT_DIR / "final_choice.json").write_text(json.dumps(
        {"run": current["name"], "settings": current,
         "changes": {k: v for k, v in current.items() if k in DEFAULTS and v != DEFAULTS[k]}}, indent=1))
    shutil.copy(run_dir(current["name"], MAIN_SEED) / "best.pt", OUT_DIR / "final_model.pt")
    return table, current["name"]


def final_choice():
    path = OUT_DIR / "final_choice.json"
    if not path.exists():
        raise FileNotFoundError("final_choice.json not found: run notebook 4 first.")
    return json.loads(path.read_text())["run"]
