"""Figures for W2. Each function saves a 300 dpi PNG to outputs/figures and returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

from data import CLASSES, OUT_DIR, augment, normalise
from train import run_dir

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    folder = OUT_DIR / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    return fig


def class_distribution(train_y, val_y, test_y):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, layout="constrained")
    for ax, (title, y) in zip(axes, [("Training", train_y), ("Validation", val_y), ("Test", test_y)]):
        n = np.bincount(np.asarray(y), minlength=7)
        ax.barh(CLASSES, n, color=BLUE, height=0.65)
        for i, v in enumerate(n):
            ax.text(v, i, f" {v:,} ({100 * v / n.sum():.1f}%)", va="center", fontsize=8.5)
        ax.set_title(f"{title} ({n.sum():,} images)")
        ax.set_xlim(0, n.max() * 1.45)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Images")
    axes[0].invert_yaxis()
    return save(fig, "fig_class_distribution")


def sample_grid(images, labels, per_class=8, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(7, per_class, figsize=(per_class * 1.0, 7.4), layout="constrained")
    for c, row in enumerate(axes):
        chosen = rng.choice(np.flatnonzero(np.asarray(labels) == c), per_class, replace=False)
        for ax, i in zip(row, chosen):
            ax.imshow(images[i, 0], cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
        row[0].set_ylabel(CLASSES[c], rotation=0, ha="right", va="center", color=INK)
    return save(fig, "fig_samples")


def not_faces(images, labels, mask, columns=12):
    """Training pictures that show no face, one copy of each, with the label they carry."""
    shown, unique = set(), []
    for i in np.flatnonzero(np.asarray(mask)):
        key = images[i].numpy().tobytes()
        if key not in shown:
            shown.add(key)
            unique.append(i)
    rows = max(1, -(-len(unique) // columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns, 1.25 * rows), layout="constrained",
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, unique):
        ax.imshow(images[i, 0], cmap="gray", vmin=0, vmax=255)
        ax.set_title(CLASSES[labels[i]], fontsize=8.5, fontweight="normal")
    return save(fig, "fig_not_faces")


def augmentation_preview(images, mean, std, n=5, versions=7, seed=0):
    torch.manual_seed(seed)
    picks = torch.linspace(0, len(images) - 1, n + 2).long()[1:-1]
    fig, axes = plt.subplots(n, versions + 1, figsize=(versions + 1, n * 1.05), layout="constrained")
    for row, i in zip(axes, picks):
        copies = augment(normalise(images[i][None].repeat(versions, 1, 1, 1), mean, std))
        shown = [normalise(images[i][None], mean, std)[0], *copies]
        for ax, im in zip(row, shown):
            ax.imshow(im[0] * std + mean, cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
    axes[0, 0].set_title("Original", fontsize=9)
    axes[0, 1].set_title("Augmented versions", fontsize=9)
    return save(fig, "fig_augmentation")


def learning_curves(name, seeds):
    """Main seed as a strong line; the other seeds faint, to show run-to-run spread."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    for k, seed in enumerate(seeds):
        h = pd.read_csv(run_dir(name, seed) / "history.csv")
        style = {"alpha": 1.0} if k == 0 else {"alpha": 0.3, "linewidth": 1.2}
        tag = (lambda s: s) if k == 0 else (lambda s: None)
        axes[0].plot(h.epoch, h.train_loss, color=BLUE, label=tag("training"), **style)
        axes[0].plot(h.epoch, h.val_loss, color=ORANGE, label=tag("validation"), **style)
        axes[1].plot(h.epoch, h.train_acc, color=BLUE, label=tag("training"), **style)
        axes[1].plot(h.epoch, h.val_acc, color=ORANGE, label=tag("validation"), **style)
        axes[2].plot(h.epoch, h.val_macro_f1, color=ORANGE, label=tag("validation"), **style)
        if k == 0:
            b = h.loc[h.val_macro_f1.idxmax()]
            axes[2].plot(b.epoch, b.val_macro_f1, "o", ms=8, color=ORANGE, mec="white", mew=2)
            axes[2].annotate(f"selected: epoch {int(b.epoch)}", (b.epoch, b.val_macro_f1),
                             xytext=(0, -22), textcoords="offset points", ha="center", fontsize=9)
    for ax, title in zip(axes, ["Cross-entropy loss", "Accuracy (%)", "Macro-F1"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    return save(fig, f"fig_curves_{name}")


def confusion(metrics, name):
    cm = np.array(metrics["confusion"])
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    for ax, values, fmt, title in [(axes[0], cm, "{:,.0f}", "Number of images"),
                                   (axes[1], 100 * share, "{:.0f}%", "Share of each true class")]:
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)     # both panels are shaded by row share
        for i in range(7):
            for j in range(7):
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_xticks(range(7), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(7), CLASSES)
        ax.grid(False)
        ax.set(title=title, xlabel="Predicted", ylabel="True")
    return save(fig, f"fig_confusion_{name}")


def misclassified(images, labels, probs, name, n=16):
    """The most confident errors."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    pred, conf = probs.argmax(1), probs.max(1)
    wrong = np.flatnonzero(pred != labels)
    wrong = wrong[np.argsort(-conf[wrong])][:n]
    fig, axes = plt.subplots(2, 8, figsize=(13, 4.2), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(images[i, 0], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"true: {CLASSES[labels[i]]}\npred: {CLASSES[pred[i]]} ({100 * conf[i]:.0f}%)",
                     fontsize=8.5, fontweight="normal")
    return save(fig, f"fig_errors_{name}")


def ablation_effects(results, table):
    """Change in macro-F1 against the baseline: seed means with +/- 1 sd, and single seeds."""
    base = table.loc["baseline", "val_macro_f1"]
    t = table.drop(index="baseline").sort_values("delta_macro_f1")
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(t) + 1.3), layout="constrained")
    ax.axvline(0, color=INK_2, lw=1)
    sd0 = table.loc["baseline", "val_macro_f1_sd"]
    ax.axvspan(-sd0, sd0, color=GRID, zorder=0, label="baseline mean ± 1 sd")
    for i, (name, r) in enumerate(t.iterrows()):
        color = BLUE if r["reliable"] else GREY
        single = results.loc[results["name"] == name, "val_macro_f1"] - base
        ax.plot(single, [i] * len(single), "o", ms=4, color=color, alpha=0.45)
        ax.errorbar(r["delta_macro_f1"], i, xerr=r["val_macro_f1_sd"], fmt="o", ms=9,
                    color=color, mec="white", mew=1.5, elinewidth=2)
    ax.plot([], [], "o", color=BLUE, label="beyond seed variation")
    ax.plot([], [], "o", color=GREY, label="within seed variation")
    ax.set_yticks(range(len(t)), t["strategy"], color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Change in validation macro-F1 against the baseline",
           title="Effect of each strategy on its own")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "fig_ablation_effects")


def per_class_heatmap(results, table):
    values = results.groupby("name")[[f"f1_{c}" for c in CLASSES]].mean().loc[table.index]
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(values) + 1.4), layout="constrained")
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(len(values)):
        for j in range(7):
            v = values.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.45 else INK)
    ax.set_xticks(range(7), CLASSES)
    ax.set_yticks(range(len(values)), table["strategy"])
    ax.grid(False)
    ax.set_title("Validation F1 per class (mean over seeds)")
    return save(fig, "fig_ablation_per_class")


def ablation_curves(table, seed):
    names = [n for n in table.index if n != "baseline"]
    base = pd.read_csv(run_dir("baseline", seed) / "history.csv")
    runs = {n: pd.read_csv(run_dir(n, seed) / "history.csv") for n in names}
    lowest = min(h.val_loss.min() for h in [base, *runs.values()])
    cols = 5
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.6 * rows + 0.4), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for k, (ax, n) in enumerate(zip(axes.flat, names)):
        h = runs[n]
        ax.plot(base.epoch, base.val_loss, color=GREY, label="baseline")
        ax.plot(h.epoch, h.val_loss, color=BLUE, label="with strategy")
        ax.set_title(table.loc[n, "strategy"], fontsize=10)
        # the baseline sets the scale, so one diverging run cannot flatten the others
        ax.set_ylim(0.95 * lowest, 1.05 * base.val_loss.max())
        if k + cols >= len(names):
            ax.set_xlabel("Epoch")
            ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation loss")
    axes[0, 0].legend(fontsize=8.5)
    return save(fig, "fig_ablation_curves")


# ---------------------------------------------------------------- final model
def build_steps(steps):
    """Validation macro-F1 after each step of the final-model construction."""
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(steps) + 1.3), layout="constrained")
    for i, r in enumerate(steps.itertuples()):
        color = BLUE if r.kept else GREY
        ax.errorbar(r.macro_f1, i, xerr=r.macro_f1_sd, fmt="o", ms=9, color=color, mec="white",
                    mew=1.5, elinewidth=2)
        ax.annotate(f"{r.macro_f1:.3f}", (r.macro_f1, i), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8.5)
    ax.plot([], [], "o", color=BLUE, label="kept")
    ax.plot([], [], "o", color=GREY, label="rejected")
    ax.set_yticks(range(len(steps)), steps["step"], color=INK)
    ax.invert_yaxis()
    ax.margins(y=0.08)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Validation macro-F1 (mean ± 1 sd over seeds)", title="Building the final model")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "fig_final_steps")


def roc_pr(labels, probs_by_model):
    """One-vs-rest ROC and precision-recall curves; one small panel per class."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    labels = np.asarray(labels)
    fig, axes = plt.subplots(2, 7, figsize=(17, 5.4), sharey="row", layout="constrained")
    rows = []
    for name, color in zip(probs_by_model, [GREY, BLUE]):
        probs = probs_by_model[name]
        for c, cls in enumerate(CLASSES):
            truth = labels == c
            fpr, tpr, _ = roc_curve(truth, probs[:, c])
            prec, rec, _ = precision_recall_curve(truth, probs[:, c])
            axes[0, c].plot(fpr, tpr, color=color, label=name)
            axes[1, c].plot(rec, prec, color=color, label=name)
            rows.append({"model": name, "class": cls, "roc_auc": roc_auc_score(truth, probs[:, c]),
                         "average_precision": average_precision_score(truth, probs[:, c]),
                         "chance_precision": truth.mean()})
    for c, cls in enumerate(CLASSES):
        axes[0, c].plot([0, 1], [0, 1], ":", color=INK_2, lw=1)
        axes[1, c].axhline((labels == c).mean(), ls=":", color=INK_2, lw=1)
        axes[0, c].set(title=cls, xlabel="False positive rate")
        axes[1, c].set(xlabel="Recall", ylim=(0, 1.03))
    axes[0, 0].set_ylabel("True positive rate")
    axes[1, 0].set_ylabel("Precision")
    axes[0, 0].legend(loc="lower right", fontsize=8.5)
    return save(fig, "fig_roc_pr"), pd.DataFrame(rows)


def reliability(curves):
    """Accuracy against confidence. Bins with fewer than 20 images are left out."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
    ax.plot([0, 1], [0, 1], ":", color=INK_2, lw=1.2, label="perfect calibration")
    for (name, bins), color in zip(curves.items(), [ORANGE, BLUE]):
        b = bins[bins["n"] >= 20]
        ax.plot(b["confidence"], b["accuracy"], "o-", ms=7, mec="white", color=color, label=name)
    ax.set(xlabel="Mean confidence", ylabel="Accuracy", xlim=(0.1, 1), ylim=(0, 1),
           title="Is the displayed confidence honest?")
    ax.legend(loc="upper left")
    return save(fig, "fig_calibration")


def coverage(curve, threshold):
    fig, ax = plt.subplots(figsize=(5.6, 4), layout="constrained")
    ax.plot(100 * curve["coverage"], curve["accuracy"], color=BLUE)
    p = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    ax.plot(100 * p["coverage"], p["accuracy"], "o", ms=9, color=BLUE, mec="white", mew=2)
    ax.annotate(f"threshold {threshold:.2f}", (100 * p["coverage"], p["accuracy"]), xytext=(8, 8),
                textcoords="offset points", fontsize=9)
    ax.set(xlabel="Faces given a label (%)", ylabel="Accuracy on those faces (%)",
           title="Accuracy when unsure faces are withheld")
    return save(fig, "fig_coverage")


def gradcam_examples(images, labels, preds, heat, picks):
    """Top row of each pair: the face. Bottom row: the same face with its Grad-CAM map."""
    fig, axes = plt.subplots(4, 7, figsize=(10.5, 6.9), layout="constrained")
    for block, title in ((0, "correct"), (1, "wrong")):
        for c in range(7):
            top, low = axes[2 * block, c], axes[2 * block + 1, c]
            for ax in (top, low):
                ax.set(xticks=[], yticks=[])
                ax.grid(False)
            i = picks[title].get(c)
            if i is None:
                top.axis("off"); low.axis("off")
                continue
            for ax in (top, low):
                ax.imshow(images[i, 0], cmap="gray", vmin=0, vmax=255)
            low.imshow(heat[i], cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            name = CLASSES[labels[i]] if title == "correct" else \
                f"{CLASSES[labels[i]]} → {CLASSES[preds[i]]}"
            top.set_title(name, fontsize=9)
        axes[2 * block, 0].set_ylabel(title.capitalize(), color=INK)
    return save(fig, "fig_gradcam_examples")


def gradcam_mean(mean_maps, mean_faces, upper_share):
    fig, axes = plt.subplots(1, 7, figsize=(13, 2.4), layout="constrained")
    for c, ax in enumerate(axes):
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
        if c not in mean_maps:
            ax.axis("off")
            continue
        ax.imshow(mean_faces[c], cmap="gray")
        ax.imshow(mean_maps[c], cmap="inferno", alpha=0.5)
        ax.set_title(CLASSES[c], fontsize=10)
        ax.set_xlabel(f"upper half: {100 * upper_share[c]:.0f}%", fontsize=8.5)
    return save(fig, "fig_gradcam_mean")


def robustness(table):
    """Accuracy of the baseline and the final model as each corruption gets stronger."""
    kinds = list(dict.fromkeys(table.loc[table["corruption"] != "none", "corruption"]))
    clean = table[table["corruption"] == "none"].set_index("model")["accuracy"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(2.6 * len(kinds), 3.3), sharey=True,
                             layout="constrained")
    for ax, kind in zip(axes, kinds):
        for model, color in zip(clean.index, [GREY, BLUE]):
            t = table[(table["corruption"] == kind) & (table["model"] == model)]
            ax.plot(["none", *t["level"]], [clean[model], *t["accuracy"]], "o-", ms=6, mec="white",
                    color=color, label=model)
        ax.set_title(kind)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].set_ylim(0, None)
    axes[0].legend(loc="lower left", fontsize=8.5)
    return save(fig, "fig_robustness")


def feature_pca(points, labels, explained):
    """The first two principal components, one highlighted class per panel."""
    labels = np.asarray(labels)
    fig, axes = plt.subplots(1, 7, figsize=(15, 2.6), sharex=True, sharey=True, layout="constrained")
    for c, ax in enumerate(axes):
        ax.scatter(*points[labels != c].T, s=3, color="#d9d9d9", linewidths=0, rasterized=True)
        ax.scatter(*points[labels == c].T, s=4, color=BLUE, linewidths=0, rasterized=True)
        ax.set_title(CLASSES[c], fontsize=10)
        ax.set(xticks=[], yticks=[], xlabel=f"PC1 ({100 * explained[0]:.0f}%)")
    axes[0].set_ylabel(f"PC2 ({100 * explained[1]:.0f}%)")
    return save(fig, "fig_pca")


def human_comparison(per_class):
    """Recall per expression on the same faces: each person, the group mean and the models."""
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    y = np.arange(7)
    people = [c for c in per_class.columns if c.startswith("person")]
    ax.hlines(y, 0, 100, color=GRID, lw=1)
    for p in people:
        ax.plot(per_class[p], y, "o", ms=4, color=GREY, label="each person" if p == people[0] else None)
    for col, color, marker in [("human mean", ORANGE, "D"), ("final model", BLUE, "o")]:
        ax.plot(per_class[col], y, marker, ms=9, color=color, mec="white", mew=1.5, label=col, ls="none")
    ax.set_yticks(y, per_class.index, color=INK)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set(xlabel="Recognised correctly (%)", xlim=(-2, 102), title="People and model on the same test faces")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "fig_human")


def live_heatmap(table, name="fig_live_test"):
    """Live test: share of correct trials for each expression and condition."""
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(table) + 1.6), layout="constrained")
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    for i in range(len(table)):
        for j in range(table.shape[1]):
            v = table.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 45 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    ax.grid(False)
    ax.set_title("Live test: trials recognised correctly")
    return save(fig, name)


def bootstrap_effects(table):
    """Paired bootstrap intervals for the change in macro-F1, one row per strategy."""
    t = table.sort_values("difference")
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.3), layout="constrained")
    ax.axvline(0, color=INK_2, lw=1)
    for i, r in enumerate(t.itertuples()):
        color = BLUE if r.p_holm < 0.05 else GREY
        ax.plot([r.low, r.high], [i, i], color=color)
        ax.plot(r.difference, i, "o", ms=8, color=color, mec="white", mew=1.5)
    ax.plot([], [], "o", color=BLUE, label="p < 0.05 after Holm correction")
    ax.plot([], [], "o", color=GREY, label="not significant")
    ax.set_yticks(range(len(t)), t["strategy"], color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Change in validation macro-F1 (95% paired bootstrap interval)",
           title="Would the effect survive a different sample of faces?")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "fig_ablation_bootstrap")


def live_confusion(counts, name="fig_live_confusion"):
    """Live test: requested expression against prediction, with 'no face' as its own column."""
    share = counts.div(counts.sum(axis=1).clip(lower=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.6, 5), layout="constrained")
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, int(counts.iloc[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if share.iloc[i, j] > 0.45 else INK)
    ax.set_xticks(range(counts.shape[1]), counts.columns, rotation=35, ha="right")
    ax.set_yticks(range(counts.shape[0]), counts.index)
    ax.grid(False)
    ax.set(title="Live test: number of trials", xlabel="Predicted", ylabel="Requested")
    return save(fig, name)


def smoothing_tradeoff(table):
    """Flicker against delay for each smoothing length."""
    fig, ax = plt.subplots(figsize=(5.6, 4), layout="constrained")
    ax.plot(table["delay_frames"], table["flicker_percent"], "o-", ms=8, mec="white", color=BLUE)
    for r in table.itertuples():
        ax.annotate(f"{r.smoothing} frames" if r.smoothing > 1 else "off",
                    (r.delay_frames, r.flicker_percent), xytext=(7, 6),
                    textcoords="offset points", fontsize=9)
    ax.set(xlabel="Delay after a change of expression (frames)",
           ylabel="Label changes while holding still (% of frames)", title="Cost and benefit of smoothing")
    return save(fig, "fig_smoothing")
