"""Real-time facial-expression recognition from a webcam.

    python src/app.py --model outputs/final_model.pt

Keys: Space start/pause, s screenshot, p panel, h help, q quit, g Grad-CAM, b face bars,
m mirror, l screen light.

The application labels the visible expression, not what a person feels. Frames are
processed in memory and are not saved, unless --record is given.
"""
import argparse
import sys
import time

import cv2
import numpy as np

from data import ROOT
from recogniser import (ExpressionRecogniser, FaceDetector, FaceSmoother, VideoRecorder, crop_face,
                        expand, open_source, saved_margin)
import screens
from screen_light import ScreenLight

FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "Facial expression recognition"
SURE, UNSURE = (224, 125, 37), (120, 120, 120)          # BGR


def draw_text(frame, text, x, y, scale=0.6, background=(30, 30, 30)):
    """White text on a filled box, readable over any background and kept inside the frame."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x = int(np.clip(x, 0, max(frame.shape[1] - w - 8, 0)))
    y = int(np.clip(y, h + 8, frame.shape[0] - base - 1))
    cv2.rectangle(frame, (x, y - h - 7), (x + w + 8, y + base), background, -1)
    cv2.putText(frame, text, (x + 4, y - 3), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_face(frame, box, probs, classes, threshold, bars):
    x, y, side = box
    best = int(probs.argmax())
    sure = probs[best] >= threshold
    color = SURE if sure else UNSURE
    cv2.rectangle(frame, (x, y), (x + side, y + side), color, 2)
    label = f"{classes[best]} {100 * probs[best]:.0f}%" if sure else \
        f"unsure ({classes[best]}? {100 * probs[best]:.0f}%)"
    draw_text(frame, label, x, y - 4, background=color)
    if bars:
        for k, c in enumerate(np.argsort(-probs)[:3]):
            top = y + side + 6 + 20 * k
            if top + 18 > frame.shape[0]:
                break
            cv2.rectangle(frame, (x, top), (x + side, top + 17), (50, 50, 50), -1)
            cv2.rectangle(frame, (x, top), (x + int(side * probs[c]), top + 17), color, -1)
            cv2.putText(frame, f"{classes[c]} {100 * probs[c]:.0f}%", (x + 4, top + 13), FONT, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)


def draw_heat(frame, box, heat):
    """Blend a Grad-CAM map over the visible part of a face."""
    x, y, side = box
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + side, frame.shape[1]), min(y + side, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    full = cv2.resize((255 * heat).astype(np.uint8), (side, side))
    colored = cv2.applyColorMap(full[y0 - y:y1 - y, x0 - x:x1 - x], cv2.COLORMAP_INFERNO)
    frame[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 0.55, colored, 0.45, 0)


class Pipeline:
    """One frame in, one annotated frame out."""

    def __init__(self, recogniser, detector, smoothing=7, margin=0.0, threshold=None):
        self.recogniser, self.detector, self.margin = recogniser, detector, margin
        self.smoother = FaceSmoother(smoothing)
        self.threshold = recogniser.threshold if threshold is None else threshold
        self.model_ms = 0.0
        self.brightness = None                 # of the largest face, or of the picture without one

    def process(self, frame, bars=True, heat=False):
        boxes = self.detector.detect(frame)
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.brightness = float((crop_face(grey, boxes[0]) if boxes else grey).mean())
        probs = []
        if boxes:
            crops = [expand(b, self.margin) for b in boxes]
            faces = [crop_face(grey, c) for c in crops]
            started = time.perf_counter()
            raw = self.recogniser.predict(faces)
            self.model_ms = 1000 * (time.perf_counter() - started)
            if heat:
                for box, h in zip(crops, self.recogniser.heat_maps(faces)):
                    draw_heat(frame, box, h)
            probs = self.smoother.update(boxes, raw)
            for box, p in zip(boxes, probs):
                draw_face(frame, box, p, self.recogniser.classes, self.threshold, bars)
        else:
            self.smoother.update([], [])
        return boxes, probs


def add_common_arguments(parser):
    parser.add_argument("--model", default=str(ROOT / "outputs" / "final_model.pt"))
    parser.add_argument("--source", default="0", help="camera number, or a video or image file")
    parser.add_argument("--detector", choices=["haar", "yunet"], default="haar")
    parser.add_argument("--yunet", default=str(ROOT / "face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--smoothing", type=int, default=7, help="frames averaged (1 = off)")
    parser.add_argument("--margin", type=float, default=saved_margin(),
                        help="extra border around a face, as a share of its width")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--threshold", type=float, help="confidence below which a face is 'unsure'")
    parser.add_argument("--output", help="annotate one frame, write it to this image file and exit")
    parser.add_argument("--auto-light", action="store_true",
                        help="turn the screen light on by itself when the face is dark")
    parser.add_argument("--record", help="save the annotated video to this MP4 file")
    args = parser.parse_args()
    if args.smoothing < 1:
        parser.error("--smoothing must be at least 1")
    try:
        pipeline = Pipeline(ExpressionRecogniser(args.model),
                            FaceDetector(args.detector, args.yunet),
                            args.smoothing, args.margin, args.threshold)
        read, release = open_source(args.source)
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Error: {error}")

    if args.output:
        frame = read()
        boxes, _ = pipeline.process(frame)
        if not boxes:
            draw_text(frame, "No face found", 10, 60)
        cv2.imwrite(args.output, frame)
        release()
        print(f"{len(boxes)} face(s) found; wrote {args.output}")
        return

    bars, heat, mirror, fps, last = True, False, str(args.source).isdigit(), 0.0, time.perf_counter()
    recorder, light = None, ScreenLight(WINDOW)
    ui = {"started": False, "paused": False, "panel": True, "help": False,
          "quit": False, "screenshot": False, "buttons": {}, "frame_shape": None}

    def on_mouse(event, x, y, flags, parameter):
        if event != cv2.EVENT_LBUTTONUP:
            return
        if light.on and ui["frame_shape"] is not None:
            frame_height, frame_width = ui["frame_shape"]
            scale = min(0.5 * light.size[0] / frame_width, 0.6 * light.size[1] / frame_height)
            shown_width, shown_height = round(frame_width * scale), round(frame_height * scale)
            left = (light.size[0] - shown_width) // 2
            top = (light.size[1] - shown_height) // 2
            x, y = int((x - left) / scale), int((y - top) / scale)
        for name, (left, top, right, bottom) in ui["buttons"].items():
            if left <= x < right and top <= y < bottom:
                if name in ("start", "intro_start"):
                    ui["started"] = True
                elif name == "pause":
                    ui["paused"] = not ui["paused"]
                elif name == "screenshot":
                    ui["screenshot"] = True
                elif name == "panel":
                    ui["panel"] = not ui["panel"]
                elif name == "help":
                    ui["help"] = not ui["help"]
                elif name == "quit":
                    ui["quit"] = True
                break

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            frame = read()
            if frame is None:
                print("The video ended or the camera stopped sending pictures.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            result_probs = []
            if ui["started"] and not ui["paused"]:
                boxes, result_probs = pipeline.process(frame, bars, heat)
                if not boxes:
                    screens.draw_no_face(frame, panel_visible=ui["panel"])
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
                last = now
                if light.is_dark(pipeline.brightness) and not light.on:
                    if args.auto_light:
                        light.switch(True)
                        args.auto_light = False    # once only, so that the l key can overrule it
                    else:
                        draw_text(frame, "Dark picture: press L for the screen light", 10,
                                  frame.shape[0] - 12, 0.6)
                if args.record:
                    recorder = recorder or VideoRecorder(args.record, frame.shape[1::-1])
                    recorder.add(frame)

            if not ui["started"]:
                intro_start = screens.draw_start_screen(frame, pipeline.recogniser.classes)
                ui["buttons"] = screens.draw_title_bar(
                    frame, panel_visible=ui["panel"], started=False)
                ui["buttons"]["intro_start"] = intro_start
            else:
                ui["buttons"] = screens.draw_title_bar(
                    frame, paused=ui["paused"], panel_visible=ui["panel"])
                if ui["panel"]:
                    probabilities = result_probs[0] if result_probs else None
                    screens.draw_expression_panel(
                        frame, probabilities, pipeline.recogniser.classes, pipeline.threshold)
                if ui["paused"]:
                    draw_text(frame, "Paused - press SPACE or Resume to continue", 12, 82, 0.55)
                if fps:
                    draw_text(frame, f"{fps:.0f} FPS | detect {pipeline.detector.last_ms:.0f} ms | "
                                     f"model {pipeline.model_ms:.0f} ms", 10, 82, 0.5)
            if ui["help"]:
                screens.draw_help(frame)
            if ui["screenshot"]:
                path = time.strftime("fer_screenshot_%Y%m%d_%H%M%S.png")
                if cv2.imwrite(path, frame):
                    print(f"Screenshot saved to {path}")
                else:
                    print(f"Could not save screenshot to {path}", file=sys.stderr)
                ui["screenshot"] = False

            ui["frame_shape"] = frame.shape[:2]
            light.show(frame)
            cv2.setMouseCallback(WINDOW, on_mouse)
            key = cv2.waitKey(1) & 0xFF
            if (ui["quit"] or key in (ord("q"), 27)
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                break
            if not ui["started"] and key in (ord(" "), 13, 10):
                ui["started"] = True
            elif key in (ord("h"), ord("H")):
                ui["help"] = not ui["help"]
            elif ui["started"] and key == ord(" "):
                ui["paused"] = not ui["paused"]
            elif ui["started"] and key in (ord("s"), ord("S")):
                ui["screenshot"] = True
            elif ui["started"] and key in (ord("p"), ord("P")):
                ui["panel"] = not ui["panel"]
            elif key == ord("g"):
                heat = not heat
            elif key == ord("b"):
                bars = not bars
            elif key == ord("m"):
                mirror = not mirror
            elif key in (ord("l"), ord("L")):
                light.switch(not light.on)
    except RuntimeError as error:
        sys.exit(f"Error: {error}")
    finally:
        light.restore()
        if recorder:
            recorder.close()
        release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
