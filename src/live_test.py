"""Guided live test: one person shows all seven expressions under one condition.

    python src/live_test.py --person 1 --pilot                 choose the crop border first
    python src/live_test.py --pilot-summary                    pick it from everyone's pilots
    python src/live_test.py --person 1 --condition normal      then one run per condition
    python src/live_test.py --summary                          combine all runs

Hold each requested expression and press SPACE; the next 30 frames are analysed. Only
numbers are stored (in outputs/live), never pictures. Press q to stop early: nothing is
saved then.
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd

from app import add_common_arguments, draw_text
from data import CLASSES, OUT_DIR
from metrics import wilson_interval
from recogniser import (SETTINGS_FILE, ExpressionRecogniser, FaceDetector, crop_face, expand,
                        open_source)
from screen_light import ScreenLight

CONDITIONS = ["normal", "dim", "dim_screen_light", "side_light", "glasses", "head_turned", "far"]
FRAMES = 30
PILOT_MARGINS = (-0.1, 0.0, 0.1, 0.2)
SMOOTHING_LENGTHS = (1, 3, 5, 7, 11, 15)
LIVE_DIR = OUT_DIR / "live"
PROBS = [f"p_{c}" for c in CLASSES]


# ---------------------------------------------------------------- recording
def record_trial(read, recogniser, detector, expression, margins, show):
    """Analyse the largest face in FRAMES frames. Returns one row per frame and margin."""
    while True:
        frame = read()
        if frame is None:
            raise RuntimeError("The camera stopped sending pictures.")
        frame = cv2.flip(frame, 1)
        for x, y, side in detector.detect(frame)[:1]:
            cv2.rectangle(frame, (x, y), (x + side, y + side), (200, 200, 200), 1)
        # the prediction stays hidden, so that people cannot adjust their face to the model
        draw_text(frame, f"Show: {expression.upper()}   then press SPACE", 10, 34, 0.8)
        key = show(frame)
        if key == ord("q"):
            return None
        if key == ord(" "):
            break

    rows, started = [], time.perf_counter()
    for number in range(FRAMES):
        frame = read()
        if frame is None:
            raise RuntimeError("The camera stopped sending pictures.")
        frame = cv2.flip(frame, 1)                 # mirrored, as in the application
        boxes = detector.detect(frame)
        if boxes:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            probs = recogniser.predict([crop_face(grey, expand(boxes[0], m)) for m in margins])
            brightness = float(crop_face(grey, boxes[0]).mean())
        else:
            brightness = np.nan
            probs = np.full((len(margins), len(CLASSES)), np.nan)
        rows += [{"expression": expression, "frame": number, "margin": m, "face_found": bool(boxes),
                  "seconds": time.perf_counter() - started, "brightness": brightness,
                  **dict(zip(PROBS, p.tolist()))}
                 for m, p in zip(margins, probs)]
        draw_text(frame, "Hold the expression...", 10, 34, 0.8)
        show(frame)
    return rows


def record(args):
    name = "pilot" if args.pilot else args.condition
    margins = PILOT_MARGINS if args.pilot else (args.margin,)
    try:
        recogniser = ExpressionRecogniser(args.model)
        detector = FaceDetector(args.detector, args.yunet)
        read, release = open_source(args.source)
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Error: {error}")

    light = ScreenLight("Live test")
    cv2.namedWindow("Live test")
    light.switch(args.condition == "dim_screen_light")

    def show(frame):
        light.show(frame)
        return cv2.waitKey(1) & 0xFF

    # every person and condition has its own fixed random order
    order_seed = 100 * args.person + (99 if args.pilot else CONDITIONS.index(args.condition))
    rows = []
    try:
        for trial, expression in enumerate(np.random.default_rng(order_seed).permutation(CLASSES)):
            result = record_trial(read, recogniser, detector, str(expression), margins, show)
            if result is None:
                sys.exit("Stopped early; nothing was saved.")
            rows += [{"person": args.person, "condition": name, "detector": args.detector,
                      "threshold": recogniser.threshold, "trial": trial, **r} for r in result]
    except RuntimeError as error:
        sys.exit(f"Error: {error}")
    finally:
        light.restore()
        release()
        cv2.destroyAllWindows()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = LIVE_DIR / f"person{args.person}_{name}_{args.detector}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved {path}")


# ---------------------------------------------------------------- summaries
def load_frames(pattern):
    files = sorted(LIVE_DIR.glob(pattern))
    if not files:
        sys.exit(f"No files matching {pattern} in {LIVE_DIR} yet.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def choose_margin():
    """Keep the border that gives the requested expression the highest mean probability."""
    frames = load_frames("person*_pilot_haar.csv").dropna(subset=PROBS)
    column = frames["expression"].map(CLASSES.index).to_numpy()
    frames["p_requested"] = frames[PROBS].to_numpy()[np.arange(len(frames)), column]
    table = frames.groupby("margin")["p_requested"].agg(["mean", "count"])
    table.to_csv(OUT_DIR / "live_pilot.csv")
    margin = float(table["mean"].idxmax())
    SETTINGS_FILE.write_text(json.dumps({"margin": margin, "pilot_people": int(frames["person"].nunique())}))
    print(table.round(3).to_string())
    print(f"\nChosen border: {margin}. The app and the live test now use it.")


def trials_from_frames(frames):
    """One row per trial: the prediction from the mean probabilities of its frames."""
    rows = []
    keys = ["detector", "condition", "person", "trial", "expression"]
    for key, g in frames.groupby(keys):
        found = g.dropna(subset=PROBS)
        mean = found[PROBS].mean().to_numpy() if len(found) else None
        confidence = float(mean.max()) if len(found) else np.nan
        rows.append({**dict(zip(keys, key)),
                     "predicted": CLASSES[int(mean.argmax())] if len(found) else "no face",
                     "confidence": confidence, "face_found": g["face_found"].mean(),
                     "brightness": g["brightness"].mean(),
                     "sure": bool(len(found) and confidence >= g["threshold"].iloc[0]),
                     "fps": (len(g) - 1) / max(g["seconds"].iloc[-1] - g["seconds"].iloc[0], 1e-6)})
    trials = pd.DataFrame(rows)
    trials["correct"] = trials["predicted"] == trials["expression"]
    return trials


def accuracy_table(trials, by):
    rows = []
    for key, g in trials.groupby(by, sort=False):
        low, high = wilson_interval(int(g["correct"].sum()), len(g))
        sure = g[g["sure"]]
        rows.append({by: key, "trials": len(g), "accuracy": 100 * g["correct"].mean(),
                     "ci_low": low, "ci_high": high, "face_found": 100 * g["face_found"].mean(),
                     "labelled_not_unsure": 100 * g["sure"].mean(),
                     "accuracy_when_labelled": 100 * sure["correct"].mean() if len(sure) else np.nan,
                     "face_brightness": g["brightness"].mean(), "fps": g["fps"].mean()})
    return pd.DataFrame(rows).set_index(by)


def smoothing_table(frames):
    """Replay the recorded probabilities with different smoothing lengths.

    Flicker is the share of frames whose label differs from the frame before, while the person
    holds one expression. Delay is measured between consecutive trials: the number of frames
    until the smoothed label first agrees with the unsmoothed prediction of the new trial.
    """
    rows = []
    for length in SMOOTHING_LENGTHS:
        alpha, changes, compared, delays = 2 / (length + 1), 0, 0, []
        for _, run in frames.dropna(subset=PROBS).groupby(["person", "condition"]):
            state, previous_target = None, None
            for _, g in run.groupby("trial"):
                p = g[PROBS].to_numpy()
                target, labels = int(p.mean(0).argmax()), []
                for row in p:
                    state = row if state is None else alpha * row + (1 - alpha) * state
                    labels.append(int(state.argmax()))
                if previous_target is not None and target != previous_target:
                    delays.append(labels.index(target) if target in labels else len(labels))
                settled = labels[len(labels) // 2:]      # the first half may still be changing over
                changes += sum(a != b for a, b in zip(settled, settled[1:]))
                compared += max(len(settled) - 1, 0)
                previous_target = target
        rows.append({"smoothing": length, "flicker_percent": 100 * changes / max(compared, 1),
                     "delay_frames": np.mean(delays) if delays else np.nan})
    return pd.DataFrame(rows)


def summarise():
    import plots
    frames = load_frames("person*.csv")
    frames = frames[frames["condition"] != "pilot"]
    if frames.empty:
        sys.exit("Only pilot files were found. Record at least one condition first.")
    everything = trials_from_frames(frames)
    everything.to_csv(OUT_DIR / "live_trials.csv", index=False)

    trials = everything[everything["detector"] == "haar"]
    if trials.empty:
        sys.exit("No runs with the Haar detector, which the main results use.")
    present = [c for c in CONDITIONS if c in set(trials["condition"])]
    by_condition = accuracy_table(trials, "condition").loc[present]
    by_condition.to_csv(OUT_DIR / "live_by_condition.csv")
    accuracy_table(trials, "person").to_csv(OUT_DIR / "live_by_person.csv")
    grid = 100 * trials.pivot_table(index="condition", columns="expression", values="correct",
                                    aggfunc="mean").reindex(index=present, columns=CLASSES)
    grid.to_csv(OUT_DIR / "live_by_expression.csv")
    plots.live_heatmap(grid)
    counts = pd.crosstab(trials["expression"], trials["predicted"]).reindex(
        index=CLASSES, columns=[*CLASSES, "no face"], fill_value=0)
    counts.to_csv(OUT_DIR / "live_confusion.csv")
    plots.live_confusion(counts)
    smoothing = smoothing_table(frames[frames["detector"] == "haar"])
    smoothing.to_csv(OUT_DIR / "live_smoothing.csv", index=False)
    plots.smoothing_tradeoff(smoothing)
    print(by_condition.round(1).to_string(), "\n")
    print(smoothing.round(2).to_string(index=False))

    # detectors are compared only on person-condition pairs recorded with both
    pairs = everything.groupby(["person", "condition"])["detector"].transform("nunique") == 2
    if pairs.any():
        detectors = accuracy_table(everything[pairs], "detector")
        detectors.to_csv(OUT_DIR / "live_detectors.csv")
        print("\n" + detectors.round(1).to_string())
    low, high = wilson_interval(int(trials["correct"].sum()), len(trials))
    print(f"\n{len(trials)} trials from {trials['person'].nunique()} people. "
          f"Overall: {100 * trials['correct'].mean():.1f}% correct (95% interval {low:.1f} to {high:.1f}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--person", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--pilot", action="store_true", help="short run that compares crop borders")
    parser.add_argument("--pilot-summary", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarise()
    elif args.pilot_summary:
        choose_margin()
    elif args.person is None or bool(args.condition) == args.pilot:
        parser.error("give --person together with either --condition or --pilot")
    else:
        record(args)


if __name__ == "__main__":
    main()
