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
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import ROOT
from recogniser import (ExpressionRecogniser, FaceDetector, FaceSmoother, VideoRecorder, crop_face,
                        expand, open_source, saved_margin)
import screens
from screen_light import ScreenLight

FONT = cv2.FONT_HERSHEY_SIMPLEX                        # only used if no TrueType font is found
WINDOW = "Facial expression recognition"

# All colours are written as (blue, green, red), the order OpenCV uses.
# One colour per expression, used for its box, its label and its bar.
EXPRESSION_COLOURS = {
    "angry":    (71, 70, 236),       # red      #EC4647
    "disgust":  (23, 138, 0),        # green    #008A17
    "fear":     (226, 76, 106),      # violet   #6A4CE2
    "happy":    (0, 166, 242),       # amber    #F2A600
    "neutral":  (148, 184, 0),       # teal     #00B894
    "sad":      (224, 125, 37),      # blue     #257DE0
    "surprise": (172, 127, 238),     # pink     #EE7FAC
}
SURE, UNSURE = (224, 125, 37), (166, 160, 154)          # BGR: SURE = any expression not listed above
PANEL = (34, 28, 24)                                    # BGR: dark background behind text and bars
SHOW_EMOJI = True                                       # set to False to hide the emoji in the label
EMOJI = {"angry": "\U0001F620", "disgust": "\U0001F922", "fear": "\U0001F628", "happy": "\U0001F604",
         "neutral": "\U0001F610", "sad": "\U0001F622", "surprise": "\U0001F632", "unsure": "\U0001F914"}
HEAT_COLOURS = cv2.COLORMAP_INFERNO                     # try COLORMAP_TURBO, COLORMAP_MAGMA or COLORMAP_JET

# Fonts are tried in order: Windows, macOS, Linux. Without any of them, OpenCV's font is used.
_FONT_FILES = {
    "regular": ["segoeui.ttf", "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/Library/Fonts/Arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "bold": ["segoeuib.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/Library/Fonts/Arial Bold.ttf", "DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "emoji": ["seguiemj.ttf", "/System/Library/Fonts/Apple Color Emoji.ttc", "NotoColorEmoji.ttf",
              "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"],
}


@lru_cache(maxsize=None)
def _font(kind, px):
    for name in _FONT_FILES[kind]:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return None


@lru_cache(maxsize=64)
def _emoji(char, px):
    """A colour emoji as a BGRA array about px high, or None if no emoji font is available."""
    for name in _FONT_FILES["emoji"]:
        for size in (px, 109, 160, 96, 64, 48):            # bitmap emoji fonts only allow fixed sizes
            try:
                font = ImageFont.truetype(name, size)
                scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
                box = scratch.textbbox((0, 0), char, font=font, embedded_color=True)
                img = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (0, 0, 0, 0))
                ImageDraw.Draw(img).text((-box[0], -box[1]), char, font=font, embedded_color=True)
            except Exception:                              # an emoji must never stop the app
                continue
            if img.getbbox() is None:
                continue
            img = img.resize((max(1, round(img.width * px / img.height)), px), Image.LANCZOS)
            return np.asarray(img)[:, :, [2, 1, 0, 3]].copy()
    return None


def _rgb(bgr):
    return int(bgr[2]), int(bgr[1]), int(bgr[0])


def _ink(background):
    """White text on dark colours, near-black text on light ones (at least 3:1 contrast either way)."""
    lin = [(c / 255) / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in _rgb(background)]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return (255, 255, 255) if 1.05 / (luminance + 0.05) >= 3 else (24, 24, 24)


def _colour(expression):
    return EXPRESSION_COLOURS.get(expression, SURE)


def _blend(frame, bgra, x, y):
    """Paste a BGRA picture onto the frame at (x, y), using its transparency; parts outside are cut."""
    h, w = bgra.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    patch = bgra[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255
    roi = frame[y0:y1, x0:x1]
    roi[:] = (patch[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)


def _rounded_panel(w, h, radius, colour, alpha):
    """An anti-aliased rounded rectangle as an RGBA Pillow image (a fresh copy, safe to draw on)."""
    return _rounded_shape(w, h, radius, tuple(int(c) for c in colour), alpha).copy()


@lru_cache(maxsize=128)
def _rounded_shape(w, h, radius, colour, alpha):
    big = Image.new("RGBA", (3 * w, 3 * h), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle((0, 0, 3 * w - 1, 3 * h - 1), radius=3 * radius,
                                          fill=(*_rgb(colour), alpha))
    return big.resize((w, h), Image.LANCZOS)


@lru_cache(maxsize=512)
def _label(text, px, background, alpha=255, bold=False, emoji=""):
    """A rounded label (optional emoji + text) as a BGRA array. Cached, as labels repeat a lot."""
    font = _font("bold" if bold else "regular", px)
    if font is None:                                       # fall back to OpenCV's own font
        scale = px / 30
        (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
        img = np.zeros((h + base + 10, w + 12, 4), np.uint8)
        img[:, :, :3], img[:, :, 3] = background, alpha
        cv2.putText(img, text, (6, h + 5), FONT, scale, (*_ink(background)[::-1], 255), 1, cv2.LINE_AA)
        return img
    ascent, descent = font.getmetrics()
    pad_x, pad_y = round(px * 0.5), round(px * 0.28)
    icon = _emoji(emoji, round(px * 1.05)) if emoji else None
    icon_w = icon.shape[1] + round(px * 0.3) if icon is not None else 0
    w = round(2 * pad_x + icon_w + font.getlength(text))
    h = ascent + descent + 2 * pad_y
    img = _rounded_panel(w, h, h // 3, background, alpha)
    ImageDraw.Draw(img).text((pad_x + icon_w, pad_y), text, font=font, fill=_ink(background))
    out = np.asarray(img)[:, :, [2, 1, 0, 3]].copy()
    if icon is not None:
        _blend_bgra(out, icon, pad_x, (h - icon.shape[0]) // 2)
    return out


def _blend_bgra(target, bgra, x, y):
    """Like _blend, but onto another BGRA picture (keeps the target's transparency)."""
    h, w = bgra.shape[:2]
    h, w = min(h, target.shape[0] - y), min(w, target.shape[1] - x)
    alpha = bgra[:h, :w, 3:4].astype(np.float32) / 255
    roi = target[y:y + h, x:x + w]
    roi[:, :, :3] = (bgra[:h, :w, :3] * alpha + roi[:, :, :3] * (1 - alpha)).astype(np.uint8)
    roi[:, :, 3] = np.maximum(roi[:, :, 3], bgra[:h, :w, 3])


def draw_text(frame, text, x, y, scale=0.6, background=(30, 30, 30)):
    """Text on a rounded, slightly see-through box, readable over any background and kept inside the frame.

    (x, y) is the lower-left corner of the text, as with cv2.putText; scale works like OpenCV's.
    """
    img = _label(text, max(12, round(30 * scale)), tuple(int(c) for c in background), 215)
    h, w = img.shape[:2]
    x = int(np.clip(x, 0, max(frame.shape[1] - w, 0)))
    y = int(np.clip(y - h + round(h * 0.3), 0, max(frame.shape[0] - h, 0)))
    _blend(frame, img, x, y)


def _corner_box(frame, x, y, side, colour):
    """Rounded corner brackets plus a faint full outline."""
    t = max(2, side // 70)
    length, r = max(12, side // 4), max(4, side // 14)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + side, frame.shape[1] - 1), min(y + side, frame.shape[0] - 1)
    if x1 > x0 and y1 > y0:                                # faint outline, 35 % opacity
        roi = frame[y0:y1 + 1, x0:x1 + 1]
        outline = roi.copy()
        cv2.rectangle(outline, (x - x0, y - y0), (x + side - x0, y + side - y0), colour, 1, cv2.LINE_AA)
        roi[:] = cv2.addWeighted(outline, 0.35, roi, 0.65, 0)
    for cx, cy, sx, sy, start in [(x, y, 1, 1, 180), (x + side, y, -1, 1, 270),
                                  (x + side, y + side, -1, -1, 0), (x, y + side, 1, -1, 90)]:
        cv2.ellipse(frame, (cx + sx * r, cy + sy * r), (r, r), 0, start, start + 90, colour, t, cv2.LINE_AA)
        cv2.line(frame, (cx + sx * r, cy), (cx + sx * length, cy), colour, t, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + sy * r), (cx, cy + sy * length), colour, t, cv2.LINE_AA)


def _dashed_box(frame, x, y, side, colour):
    t = max(2, side // 90)
    dash = max(6, side // 18)
    for (ax, ay), (bx, by) in [((x, y), (x + side, y)), ((x + side, y), (x + side, y + side)),
                               ((x + side, y + side), (x, y + side)), ((x, y + side), (x, y))]:
        steps = max(1, int(side / (1.8 * dash)))
        for k in range(steps + 1):
            f0, f1 = k / steps * (1 - dash / side), min(1.0, k / steps * (1 - dash / side) + dash / side)
            cv2.line(frame, (int(ax + (bx - ax) * f0), int(ay + (by - ay) * f0)),
                     (int(ax + (bx - ax) * f1), int(ay + (by - ay) * f1)), colour, t, cv2.LINE_AA)


def _bars_panel(probs, classes, sure, px, min_width):
    """Top three expressions: name, bar and percentage in three lined-up columns, as BGRA."""
    regular, bold = _font("regular", px), _font("bold", px)
    pad, gap = round(px * 0.7), round(px * 0.6)
    row = round(px * 1.75)
    name_w = max(bold.getlength(c.capitalize()) for c in classes)
    pct_w = regular.getlength("100%")
    w = max(min_width, round(2 * pad + name_w + pct_w + 2 * gap + 5 * px))
    h = 2 * pad + 3 * row - round(px * 0.4)
    img = _rounded_panel(w, h, round(px * 0.6), PANEL, 200)
    draw = ImageDraw.Draw(img)
    bar_x0, bar_x1 = round(pad + name_w + gap), round(w - pad - pct_w - gap)
    bar_h = max(6, round(px * 0.5))
    ascent, descent = regular.getmetrics()
    for k, c in enumerate(np.argsort(-probs)[:3]):
        top = pad + k * row
        mid = top + (ascent + descent) // 2
        font = bold if k == 0 else regular
        ink = (255, 255, 255) if k == 0 else (200, 200, 200)
        draw.text((pad, top), classes[c].capitalize(), font=font, fill=ink)
        pct = f"{100 * probs[c]:.0f}%"
        draw.text((w - pad - font.getlength(pct), top), pct, font=font, fill=ink)
        fill = _rgb(_colour(classes[c]) if sure else UNSURE)
        draw.rounded_rectangle((bar_x0, mid - bar_h // 2, bar_x1, mid + bar_h // 2), radius=bar_h // 2,
                               fill=(78, 78, 84, 255))
        end = bar_x0 + round((bar_x1 - bar_x0) * float(probs[c]))
        if end - bar_x0 >= bar_h:
            draw.rounded_rectangle((bar_x0, mid - bar_h // 2, end, mid + bar_h // 2), radius=bar_h // 2,
                                   fill=(*fill, 255))
    return np.asarray(img)[:, :, [2, 1, 0, 3]].copy()


def _draw_bars_opencv(frame, x, y, side, probs, classes, colour):
    """Simple bars with OpenCV's font, used only if no TrueType font is found."""
    for k, c in enumerate(np.argsort(-probs)[:3]):
        top = y + side + 6 + 20 * k
        if top + 18 > frame.shape[0]:
            break
        cv2.rectangle(frame, (x, top), (x + side, top + 17), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, top), (x + int(side * probs[c]), top + 17), colour, -1)
        cv2.putText(frame, f"{classes[c]} {100 * probs[c]:.0f}%", (x + 4, top + 13), FONT, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)


def draw_face(frame, box, probs, classes, threshold, bars):
    x, y, side = box
    best = int(probs.argmax())
    sure = probs[best] >= threshold
    colour = _colour(classes[best]) if sure else UNSURE
    if sure:
        _corner_box(frame, x, y, side, colour)
    else:
        _dashed_box(frame, x, y, side, colour)

    label = f"{classes[best].capitalize()} {100 * probs[best]:.0f}%" if sure else \
        f"unsure ({classes[best]}? {100 * probs[best]:.0f}%)"
    emoji = EMOJI.get(classes[best] if sure else "unsure", "") if SHOW_EMOJI else ""
    img = _label(label, int(np.clip(side * 0.12, 22, 38)), colour, 255, True, emoji)
    h, w = img.shape[:2]
    lx = int(np.clip(x, 0, max(frame.shape[1] - w, 0)))
    ly = y - h - 8 if y - h - 8 >= 0 else y + 8          # above the box, or just inside it at the top edge
    _blend(frame, img, lx, ly)

    if not bars:
        return
    if _font("regular", 16) is None:
        _draw_bars_opencv(frame, x, y, side, probs, classes, colour)
        return
    panel = _bars_panel(probs, classes, sure, int(np.clip(side * 0.08, 15, 22)), side)
    ph, pw = panel.shape[:2]
    fh, fw = frame.shape[:2]
    if y + side + 10 + ph <= fh:                           # below the face if it fits
        px, py = x, y + side + 10
    elif x + side + 10 + pw <= fw:                         # otherwise to its right
        px, py = x + side + 10, y
    else:                                                  # otherwise to its left
        px, py = x - pw - 10, y
    _blend(frame, panel, int(np.clip(px, 0, max(fw - pw, 0))), int(np.clip(py, 0, max(fh - ph, 0))))


def draw_heat(frame, box, heat):
    """Blend a Grad-CAM map over the visible part of a face: strong where the map is high, clear where it is low."""
    x, y, side = box
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + side, frame.shape[1]), min(y + side, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    full = cv2.resize(heat.astype(np.float32), (side, side))[y0 - y:y1 - y, x0 - x:x1 - x]
    full = np.clip(full, 0, 1)
    colored = cv2.applyColorMap((255 * full).astype(np.uint8), HEAT_COLOURS)
    alpha = (0.1 + 0.6 * full ** 1.5)[:, :, None]          # low regions stay almost clear
    roi = frame[y0:y1, x0:x1]
    roi[:] = (colored * alpha + roi * (1 - alpha)).astype(np.uint8)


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
