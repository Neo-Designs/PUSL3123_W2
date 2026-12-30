"""Analyses of the final model: calibration, significance, robustness, features and people."""
import base64
import io
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from data import CLASSES, OUT_DIR
from evaluate import load_checkpoint
from metrics import compute_metrics
from train import predict, run_dir


# ---------------------------------------------------------------- calibration
def fit_temperature(logits, labels):
    """One number T that divides the logits, chosen to minimise validation loss (Guo et al., 2017).

    T > 1 softens over-confident predictions. The predicted class never changes.
    """
    logits, labels = torch.as_tensor(logits), torch.as_tensor(labels)
    grid = torch.arange(0.5, 5.001, 0.01)
    losses = torch.stack([F.cross_entropy(logits / t, labels) for t in grid])
    return round(float(grid[losses.argmin()]), 2)


def calibration_bins(probs, labels, bins=10):
    conf, right = probs.max(1), probs.argmax(1) == labels
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return pd.DataFrame([{"bin": b, "n": int((which == b).sum()),
                          "confidence": conf[which == b].mean() if (which == b).any() else np.nan,
                          "accuracy": right[which == b].mean() if (which == b).any() else np.nan}
                         for b in range(bins)])


def expected_calibration_error(bins):
    b = bins[bins["n"] > 0]
    return float((b["n"] * (b["confidence"] - b["accuracy"]).abs()).sum() / b["n"].sum())


def coverage_curve(probs, labels):
    """Accuracy on the faces whose confidence reaches each threshold."""
    conf, right = probs.max(1), probs.argmax(1) == labels
    rows = [{"threshold": t, "coverage": (conf >= t).mean(), "accuracy": 100 * right[conf >= t].mean()}
            for t in np.arange(0.15, 0.96, 0.01) if (conf >= t).sum() >= 50]
    return pd.DataFrame(rows)


def choose_threshold(curve, target=80.0, minimum_coverage=0.6):
    """Lowest confidence giving `target` accuracy while at least 60% of faces keep a label."""
    allowed = curve[curve["coverage"] >= minimum_coverage]
    good = allowed[allowed["accuracy"] >= target]
    row = good.iloc[0] if len(good) else allowed.iloc[-1]
    return round(float(row["threshold"]), 2)


# ---------------------------------------------------------------- significance
def mcnemar(labels, pred_a, pred_b):
    """Exact McNemar test: do two models differ on the images where only one is right?"""
    from scipy.stats import binomtest
    a, b = pred_a == labels, pred_b == labels
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_first_right": only_a, "only_second_right": only_b,
            "p_value": float(binomtest(only_a, n, 0.5).pvalue) if n else 1.0}


def macro_f1_from_confusion(cm):
    """Macro-F1 for an array of confusion matrices, shape (..., 7, 7)."""
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    total = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * hits, total, out=np.zeros_like(hits, dtype=float), where=total > 0).mean(-1)


def holm(p_values):
    """Holm's step-down correction for testing several strategies at once."""
    p = np.asarray(p_values, float)
    order, adjusted, highest = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = highest
    return adjusted


def paired_bootstrap(names, seeds, draws=2000, seed=0):
    """Change in macro-F1 against the baseline, with intervals from resampled validation images.

    Every draw applies the same images to both models, and scores are averaged over the seeds.
    The interval covers the choice of images; the spread between seeds is reported separately.
    """
    labels = saved_logits("baseline", seeds[0], "val")[1]
    weights = np.random.default_rng(seed).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=draws).astype(np.float32)
    weights = np.vstack([np.ones(len(labels), np.float32), weights])    # row 0: the real sample

    def scores(name):
        total = 0
        for s in seeds:
            cell = labels * 7 + saved_logits(name, s, "val")[0].argmax(1)
            cm = (weights @ np.eye(49, dtype=np.float32)[cell]).reshape(-1, 7, 7)
            total = total + macro_f1_from_confusion(cm)
        return total / len(seeds)

    base, rows = scores("baseline"), []
    for name in names:
        diff = scores(name) - base
        low, high = np.percentile(diff[1:], [2.5, 97.5])
        tail = min((diff[1:] <= 0).mean(), (diff[1:] >= 0).mean())
        rows.append({"name": name, "difference": diff[0], "low": low, "high": high,
                     "p_value": min(1.0, 2 * max(tail, 1 / draws))})
    table = pd.DataFrame(rows).set_index("name")
    table["p_holm"] = holm(table["p_value"])
    return table


# ---------------------------------------------------------------- averaging predictions
def averaging_table(name, seeds, main_seed, images, labels, device="cpu"):
    """Accuracy gained by averaging a mirrored copy or several seeds, against its cost in time."""
    probs = {}
    for s in seeds:
        model, ckpt = load_checkpoint(name, s, device)
        for flipped in (False, True):
            x = images.flip(-1) if flipped else images
            probs[s, flipped] = predict(model, x, ckpt["mean"], ckpt["std"], device).softmax(1).numpy()
    rows = []
    for text, used, flips in [("Single model", [main_seed], [False]),
                              ("Single model + mirrored copy", [main_seed], [False, True]),
                              (f"{len(seeds)} seeds averaged", seeds, [False]),
                              (f"{len(seeds)} seeds + mirrored copy", seeds, [False, True])]:
        parts = [probs[s, f] for s in used for f in flips]
        m = compute_metrics(labels, np.mean(parts, 0))
        rows.append({"method": text, "accuracy (%)": m["accuracy"], "macro-F1": m["macro_f1"],
                     "forward passes per face": len(parts)})
    return pd.DataFrame(rows).set_index("method")


# ---------------------------------------------------------------- robustness
def _blur(x, sigma):
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k[None, None, None, :])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[None, None, :, None])


def _rotate(x, degrees):
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]])
    grid = F.affine_grid(theta[None].repeat(len(x), 1, 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def _cover(x, top, bottom):
    x = x.clone()
    x[:, :, top:bottom, :] = x.mean((2, 3), keepdim=True)
    return x


def corruptions():
    """Name, level and function. Levels imitate problems expected with a webcam."""
    noise = torch.Generator()

    def add_noise(x, sd):
        return x + sd * torch.randn(x.shape, generator=noise.manual_seed(0))

    def low_res(x, size):
        small = F.interpolate(x, size=size, mode="area")
        return F.interpolate(small, size=48, mode="bilinear", align_corners=False)

    out = [("none", "none", lambda x: x)]
    out += [("Darker", f"{int(100 * f)}%", lambda x, f=f: x * f) for f in (0.7, 0.45, 0.2)]
    out += [("Blur", f"σ {s}", lambda x, s=s: _blur(x, s)) for s in (1, 2, 3)]
    out += [("Noise", f"sd {s}", lambda x, s=s: add_noise(x, s)) for s in (10, 25, 40)]
    out += [("Rotation", f"{d}°", lambda x, d=d: _rotate(x, d)) for d in (10, 20, 35)]
    out += [("Far away", f"{p} px", lambda x, p=p: low_res(x, p)) for p in (24, 16, 10)]
    out += [("Covered", "eyes", lambda x: _cover(x, 10, 24)),
            ("Covered", "mouth", lambda x: _cover(x, 30, 46))]
    return out


def robustness_table(models_by_name, images, labels, device="cpu"):
    """Accuracy and per-class recall of each model on corrupted copies of the same images."""
    rows = []
    for kind, level, fn in corruptions():
        x = fn(images.float()).round().clamp(0, 255).to(torch.uint8)
        for name, (model, ckpt) in models_by_name.items():
            m = compute_metrics(labels, predict(model, x, ckpt["mean"], ckpt["std"], device).softmax(1))
            rows.append({"model": name, "corruption": kind, "level": level, "accuracy": m["accuracy"],
                         "macro_f1": m["macro_f1"],
                         **{f"recall_{c}": m["per_class"][c]["recall"] for c in CLASSES}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- features and weights
@torch.no_grad()
def embeddings(model, images, mean, std, device="cpu"):
    """Input of the output layer: the representation the classifier works with."""
    last = model.classifier[-1]
    stored = []
    handle = last.register_forward_pre_hook(lambda _m, inputs: stored.append(inputs[0].cpu()))
    predict(model, images, mean, std, device)
    handle.remove()
    return torch.cat(stored).numpy()


def feature_space(features, labels):
    """Two principal components, and the silhouette score in the full feature space."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    pca = PCA(n_components=2, random_state=0)
    points = pca.fit_transform(StandardScaler().fit_transform(features))
    return points, pca.explained_variance_ratio_, float(
        silhouette_score(features, np.asarray(labels), sample_size=3000, random_state=0))


def weight_norms(names, seeds):
    """Size of the first fully connected layer. Dropout is often said to act like L2; here is a check."""
    rows = []
    for name in names:
        for seed in seeds:
            model, _ = load_checkpoint(name, seed)
            w = next(m for m in model.classifier if isinstance(m, torch.nn.Linear)).weight
            rows.append({"run": name, "seed": seed, "l2_norm": float(w.detach().norm()),
                         "mean_abs_weight": float(w.detach().abs().mean())})
    return pd.DataFrame(rows).groupby("run")[["l2_norm", "mean_abs_weight"]].agg(["mean", "std"]).loc[names]


# ---------------------------------------------------------------- people and the model
def make_human_study(images, labels, per_class=15, seed=42):
    """Write a self-contained labelling page. The answers are kept in a separate file."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    index = np.concatenate([rng.choice(np.flatnonzero(labels == c), min(per_class, (labels == c).sum()),
                                       replace=False) for c in range(7)])
    rng.shuffle(index)
    faces = []
    for i in index:
        buffer = io.BytesIO()
        Image.fromarray(images[i, 0].numpy()).save(buffer, "PNG")
        faces.append(base64.b64encode(buffer.getvalue()).decode())
    pd.DataFrame({"face": range(len(index)), "test_index": index,
                  "label": [CLASSES[labels[i]] for i in index]}).to_csv(OUT_DIR / "human_key.csv", index=False)
    (OUT_DIR / "human").mkdir(exist_ok=True)
    page = HUMAN_PAGE.replace("__FACES__", json.dumps(faces)).replace("__CLASSES__", json.dumps(CLASSES))
    path = OUT_DIR / "human_study.html"
    path.write_text(page, encoding="utf-8")
    return path


HUMAN_PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Expression labelling</title>
<style>body{font:17px system-ui,sans-serif;max-width:520px;margin:24px auto;padding:0 16px;text-align:center;color:#191919}
img{width:288px;height:288px;image-rendering:auto;border:1px solid #c2c2c2;margin:12px}
button{font:inherit;padding:10px 14px;margin:4px;border:1px solid #8a8a8a;border-radius:6px;background:#fff;cursor:pointer}
button:hover{background:#eaf2fc}input{font:inherit;padding:8px;width:4em}</style>
<div id="start"><h1>Which expression is shown?</h1>
<p>Choose the expression each face shows. Work alone, go with your first impression, and do not look anything up.</p>
<p>Your member number (1 to 4): <input id="who" type="number" min="1" max="4"></p><button id="go">Start</button></div>
<div id="task" hidden><p id="count"></p><img id="face" alt="Face to label"><div id="choices"></div>
<p>Keys 1 to 7 also work.</p><button id="back">Undo last answer</button></div>
<div id="end" hidden><h1>Finished</h1><p>Save your answers and put the file in the group's <b>outputs/human</b> folder.</p>
<button id="save">Save answers</button></div>
<script>const F=__FACES__,C=__CLASSES__,A=[],$=i=>document.getElementById(i);let who;
function show(){if(A.length===F.length){$('task').hidden=true;$('end').hidden=false;return}
$('count').textContent=`Face ${A.length+1} of ${F.length}`;$('face').src='data:image/png;base64,'+F[A.length]}
function answer(c){if($('task').hidden)return;A.push(c);show()}
C.forEach((c,i)=>{const b=document.createElement('button');b.textContent=`${i+1} ${c}`;b.onclick=()=>answer(c);$('choices').append(b)});
$('go').onclick=()=>{who=+$('who').value;if(!(who>=1&&who<=4)){alert('Enter a number from 1 to 4.');return}
$('start').hidden=true;$('task').hidden=false;show()};
$('back').onclick=()=>{A.pop();show()};
addEventListener('keydown',e=>{const c=C[+e.key-1];if(c&&!e.repeat)answer(c)});
$('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob(['face,answer\\n'+A.map((c,i)=>i+','+c).join('\\n')],{type:'text/csv'}));
a.download=`person${who}.csv`;a.click()};</script></html>"""


def human_results(model_probs):
    """Compare people with a model on the same faces. Returns None until answers exist."""
    files = sorted((OUT_DIR / "human").glob("person*.csv"))
    if not files:
        return None
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(OUT_DIR / "human_key.csv")
    answers = {f.stem.replace("person", "person "): pd.read_csv(f).set_index("face")["answer"].reindex(key["face"]).to_numpy()
               for f in files}
    model = np.array(CLASSES)[model_probs[key["test_index"]].argmax(1)]
    truth = key["label"].to_numpy()

    def recall(pred):
        return [100 * (pred[truth == c] == c).mean() for c in CLASSES]

    table = pd.DataFrame({p: recall(a) for p, a in answers.items()}, index=CLASSES)
    table["human mean"] = table.mean(axis=1)
    table["final model"] = recall(model)
    names = list(answers)
    kappas = [cohen_kappa_score(answers[a], answers[b])
              for i, a in enumerate(names) for b in names[i + 1:]]
    return {"per_class": table, "faces": len(key), "people": len(names),
            "overall": {**{p: 100 * (a == truth).mean() for p, a in answers.items()},
                        "final model": 100 * (model == truth).mean()},
            "mean_pairwise_kappa": float(np.mean(kappas)) if kappas else None}


def saved_logits(name, seed, split):
    z = np.load(run_dir(name, seed) / f"{split}_predictions.npz")
    return z["logits"], z["labels"]


def softmax(logits, temperature=1.0):
    return torch.softmax(torch.as_tensor(logits) / temperature, 1).numpy()
