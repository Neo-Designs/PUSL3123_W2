"""Drawing helpers for the webcam application's on-screen interface."""
import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
TITLE_BAR_HEIGHT = 36
EXPRESSION_COLOURS = {
    "angry": (71, 70, 236),
    "disgust": (23, 138, 0),
    "fear": (226, 76, 106),
    "happy": (0, 166, 242),
    "neutral": (148, 184, 0),
    "sad": (224, 125, 37),
    "surprise": (172, 127, 238),
}
BACKGROUND = (34, 28, 24)
PANEL = (34, 28, 24)
BUTTON = (50, 50, 50)
TRACK = (78, 78, 84)
SURE = (224, 125, 37)
UNSURE = (166, 160, 154)
MUTED = (200, 200, 200)
WHITE = (255, 255, 255)
BORDER = (78, 78, 84)


def _text_width(text, scale, thickness=1):
    return cv2.getTextSize(str(text), FONT, scale, thickness)[0][0]


def _fit_text(text, max_width, scale, thickness=1):
    """Return a single line that fits the requested pixel width."""
    text = str(text)
    if max_width <= 0:
        return ""
    if _text_width(text, scale, thickness) <= max_width:
        return text
    suffix = "..."
    if _text_width(suffix, scale, thickness) > max_width:
        return ""
    shortened = text
    while shortened and _text_width(shortened + suffix, scale, thickness) > max_width:
        shortened = shortened[:-1]
    return shortened.rstrip() + suffix


def _wrap_text(text, max_width, scale, max_lines=2):
    """Wrap words within the available width and ellipsize any remaining text."""
    words = str(text).split()
    if max_width <= 0 or max_lines <= 0:
        return []
    lines, current = [], ""
    while words:
        word = words.pop(0)
        candidate = f"{current} {word}".strip()
        if current and _text_width(candidate, scale) > max_width:
            lines.append(current)
            current = word
            if len(lines) == max_lines:
                remainder = " ".join([current] + words)
                lines[-1] = _fit_text(remainder, max_width, scale)
                return lines
        elif not current and _text_width(word, scale) > max_width:
            current = _fit_text(word, max_width, scale)
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[:max_lines]


def _text(frame, text, x, y, scale=0.5, color=WHITE, thickness=1, max_width=None):
    """Draw a bounded, single-line label with a safe baseline."""
    height, width = frame.shape[:2]
    if height < 3 or width < 1:
        return
    x = int(np.clip(x, 0, width - 1))
    available = width - x if max_width is None else min(width - x, max_width)
    text = _fit_text(text, max(0, available), scale, thickness)
    if not text:
        return
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    if text_width > available:
        scale *= available / max(text_width, 1)
        (text_width, text_height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    if text_height >= height:
        return
    y = int(np.clip(y, text_height + 1, height - 1))
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _centered_text(frame, text, center_x, y, scale, color, max_width, thickness=1):
    text = _fit_text(text, max_width, scale, thickness)
    if not text:
        return
    x = center_x - _text_width(text, scale, thickness) // 2
    _text(frame, text, x, y, scale, color, thickness, max_width)


def _expression_colour(category):
    return EXPRESSION_COLOURS.get(str(category).lower(), SURE)


def _rounded_rectangle(frame, rect, color, radius=8, thickness=-1, alpha=1.0):
    if alpha < 1.0:
        overlay = frame.copy()
        _rounded_rectangle(overlay, rect, color, radius, thickness)
        frame[:] = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)
        return
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = rect
    x1, x2 = int(np.clip(x1, 0, width)), int(np.clip(x2, 0, width))
    y1, y2 = int(np.clip(y1, 0, height)), int(np.clip(y2, 0, height))
    if x2 <= x1 or y2 <= y1:
        return
    radius = min(radius, (x2 - x1 - 1) // 2, (y2 - y1 - 1) // 2)
    if radius <= 0:
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, thickness, cv2.LINE_AA)
        return
    if thickness < 0:
        cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius - 1, y2 - 1), color, -1)
        cv2.rectangle(frame, (x1, y1 + radius), (x2 - 1, y2 - radius - 1), color, -1)
        for cx, cy in ((x1 + radius, y1 + radius), (x2 - radius - 1, y1 + radius),
                       (x1 + radius, y2 - radius - 1), (x2 - radius - 1, y2 - radius - 1)):
            cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(frame, (x1 + radius, y1), (x2 - radius - 1, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1 + radius, y2 - 1), (x2 - radius - 1, y2 - 1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + radius), (x1, y2 - radius - 1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2 - 1, y1 + radius), (x2 - 1, y2 - radius - 1), color, thickness, cv2.LINE_AA)
    for center, start, end in (((x1 + radius, y1 + radius), 180, 270),
                               ((x2 - radius - 1, y1 + radius), 270, 360),
                               ((x2 - radius - 1, y2 - radius - 1), 0, 90),
                               ((x1 + radius, y2 - radius - 1), 90, 180)):
        cv2.ellipse(frame, center, (radius, radius), 0, start, end,
                    color, thickness, cv2.LINE_AA)


def panel_width_for(frame_width):
    """Return a sidebar width near 24% of the feed, bounded for narrow frames."""
    return min(frame_width, max(120, min(300, int(round(frame_width * 0.24)))))


def _button(frame, label, rect, selected=False):
    x1, y1, x2, y2 = rect
    height, width = frame.shape[:2]
    x1, x2 = int(np.clip(x1, 0, width)), int(np.clip(x2, 0, width))
    y1, y2 = int(np.clip(y1, 0, height)), int(np.clip(y2, 0, height))
    if x2 <= x1 or y2 <= y1:
        return
    fill = SURE if selected else BUTTON
    _rounded_rectangle(frame, (x1, y1, x2, y2), fill, radius=6)
    _rounded_rectangle(frame, (x1, y1, x2, y2), BORDER, radius=6, thickness=1)
    max_width = max(0, x2 - x1 - 8)
    label = _fit_text(label, max_width, 0.36)
    if label:
        (text_width, text_height), _ = cv2.getTextSize(label, FONT, 0.36, 1)
        scale = min(0.36, max_width / max(text_width, 1) * 0.36)
        text_width, text_height = cv2.getTextSize(label, FONT, scale, 1)[0]
        _text(frame, label, x1 + max(3, (x2 - x1 - text_width) // 2),
              y1 + (y2 - y1 + text_height) // 2, scale, WHITE, max_width=max_width)


def draw_title_bar(frame, paused=False, panel_visible=True, started=True):
    """Draw a compact title bar with non-overlapping controls and matching hit regions."""
    height, width = frame.shape[:2]
    if not height or not width:
        return {}
    bar_height = min(TITLE_BAR_HEIGHT, height)
    cv2.rectangle(frame, (0, 0), (width - 1, bar_height - 1), BACKGROUND, -1)
    controls = ([("pause", "Resume" if paused else "Pause"),
                 ("screenshot", "Snap"),
                 ("panel", "Hide" if panel_visible else "Show"),
                 ("help", "Help"), ("quit", "Quit")] if started else
                [("start", "Start"), ("help", "Help"), ("quit", "Quit")])
    padding, gap = min(7, width // 32), min(3, width // 200)
    count = len(controls)
    available = max(0, width - 2 * padding - gap * (count - 1))
    if available < count:
        controls = []
        count = 0
    title_min = min(220, int(width * 0.32))
    button_width = max(1, min(64, (available - title_min) // max(count, 1)))
    controls_width = count * button_width + max(0, count - 1) * gap
    first_x = width - padding - controls_width
    title_max = max(0, first_x - padding - 8)
    title = _fit_text("FER2013 | Expression Recognition", title_max, 0.48)
    (_, text_height), _ = cv2.getTextSize(title, FONT, 0.48, 1) if title else ((0, 0), 0)
    _text(frame, title, padding, (bar_height + text_height) // 2, 0.48, WHITE, max_width=title_max)

    button_height = max(1, min(27, bar_height - 8))
    button_y = max(0, (bar_height - button_height) // 2)
    regions = {}
    for index, (name, label) in enumerate(controls):
        x1 = first_x + index * (button_width + gap)
        rect = (x1, button_y, min(width - padding, x1 + button_width), button_y + button_height)
        _button(frame, label, rect, selected=(name == "start" and not started))
        regions[name] = rect
    return regions


def draw_start_screen(frame, classes):
    """Draw a centered introduction and return the Start button hit region."""
    height, width = frame.shape[:2]
    if height < 1 or width < 1:
        return (0, 0, 0, 0)
    overlay = np.full_like(frame, BACKGROUND)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    card_width = min(max(1, width - 24), 720)
    card_height = min(max(1, height - 24), 390)
    left, top = max(0, (width - card_width) // 2), max(0, (height - card_height) // 2)
    right, bottom = min(width, left + card_width), min(height, top + card_height)
    _rounded_rectangle(frame, (left, top, right, bottom), PANEL, radius=12)
    _rounded_rectangle(frame, (left, top, right, bottom), BORDER, radius=12, thickness=1)

    inset = min(30, max(12, card_width // 14))
    content_width = max(0, card_width - 2 * inset)
    scale = min(1.0, card_width / 600, card_height / 330)
    title_scale, body_scale = 0.72 * scale, 0.45 * scale
    cursor = top + int(57 * scale)
    _centered_text(frame, "Facial Expression Recognition", (left + right) // 2,
                   cursor, title_scale, WHITE, content_width, 2)
    cursor += int(36 * scale)
    _centered_text(frame, "Live predictions using the FER2013 dataset",
                   (left + right) // 2, cursor, body_scale, MUTED, content_width)
    cursor += int(34 * scale)

    categories = "Categories: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise."
    caveat = "Predictions describe visible expressions, not definitive emotional states."
    lines = _wrap_text(categories, content_width, body_scale, max_lines=2)
    line_height = max(14, int(22 * scale))
    for line in lines:
        _centered_text(frame, line, (left + right) // 2, cursor,
                       body_scale, WHITE, content_width)
        cursor += line_height
    cursor += int(8 * scale)
    for line in _wrap_text(caveat, content_width, body_scale, max_lines=2):
        _centered_text(frame, line, (left + right) // 2, cursor,
                       body_scale, MUTED, content_width)
        cursor += line_height

    button_width = min(220, content_width)
    button_height = min(max(30, int(42 * scale)), card_height)
    button_left = max(left, (left + right - button_width) // 2)
    button_top = max(top, bottom - button_height - max(12, inset))
    start_rect = (button_left, button_top, button_left + button_width, button_top + button_height)
    _button(frame, "Start live recognition", start_rect, selected=True)
    return start_rect


def draw_expression_panel(frame, probabilities, classes, threshold):
    """Draw all class probabilities in a slim sidebar; return top label/confidence/sureness."""
    height, width = frame.shape[:2]
    if not height or not width:
        return None, 0.0, False
    panel_width = panel_width_for(width)
    left, top = width - panel_width, min(TITLE_BAR_HEIGHT, height - 1)
    cv2.rectangle(frame, (left, top), (width - 1, height - 1), PANEL, -1)
    cv2.line(frame, (left, top), (left, height - 1), BORDER, 1)
    text_width = max(0, panel_width - 20)
    _text(frame, "EXPRESSION SCORES", left + 10, min(height - 1, top + 20),
          0.35, WHITE, max_width=text_width)

    probs = None if probabilities is None else np.asarray(probabilities, dtype=float).reshape(-1)
    valid = probs is not None and len(probs) == len(classes) and len(classes) > 0
    if valid:
        probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        best = int(probs.argmax())
        confidence = float(probs[best])
        sure = confidence >= threshold
        status = f"TOP: {classes[best]} {confidence * 100:.0f}%" if sure else \
            f"unsure {confidence * 100:.0f}%"
        _text(frame, status, left + 10, min(height - 1, top + 43),
              0.39, WHITE if sure else MUTED, max_width=text_width)
    else:
        best, confidence, sure = -1, 0.0, False
        _text(frame, "Move into the light", left + 10, min(height - 1, top + 43),
              0.38, MUTED, max_width=text_width)

    content_top = min(height, top + 54)
    available = max(0, height - content_top)
    row_height = max(18, min(44, available // max(len(classes), 1)))
    bar_left = min(width - 1, left + 10)
    bar_right = max(bar_left, width - 10)
    for index, category in enumerate(classes):
        y = content_top + index * row_height
        if y >= height:
            break
        row_bottom = min(height - 1, y + row_height - 1)
        if index == best and valid:
            cv2.rectangle(frame, (min(width - 1, left + 4), y),
                          (max(min(width - 1, left + 4), width - 2), row_bottom),
                          BUTTON, -1)
        value = float(probs[index]) if valid else 0.0
        label = f"{str(category).capitalize()}  {value * 100:.0f}%" if valid else \
            f"{str(category).capitalize()}  --"
        _text(frame, label, left + 10, min(height - 1, y + min(15, row_height - 2)),
              0.39, WHITE, max_width=text_width)
        bar_top = y + max(1, row_height - 10)
        bar_bottom = min(height - 1, y + row_height - 4)
        if bar_bottom >= bar_top and bar_right > bar_left:
            cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), TRACK, -1)
            fill_right = min(bar_right, bar_left + int((bar_right - bar_left) * value))
            if fill_right > bar_left:
                colour = _expression_colour(category) if sure else UNSURE
                cv2.rectangle(frame, (bar_left, bar_top), (fill_right, bar_bottom), colour, -1)
    return (classes[best] if valid else None), confidence, sure


def draw_no_face(frame, panel_visible=True):
    """Center a contrast pill in the usable video area, outside the optional sidebar."""
    height, width = frame.shape[:2]
    if not height or not width:
        return
    video_width = width - panel_width_for(width) if panel_visible else width
    max_text_width = max(0, video_width - 28)
    lines = _wrap_text("Move into the light and face the camera", max_text_width, 0.58, 2)
    if not lines:
        return
    line_height = cv2.getTextSize("Ag", FONT, 0.58, 1)[0][1] + 7
    widest = max(_text_width(line, 0.58) for line in lines)
    pill_width = min(video_width, widest + 24)
    pill_height = min(height, len(lines) * line_height + 12)
    x = max(0, (video_width - pill_width) // 2)
    y = max(0, min((TITLE_BAR_HEIGHT + height - pill_height) // 2,
                   max(0, height - pill_height)))
    x2, y2 = min(video_width, x + pill_width), min(height, y + pill_height)
    if x2 <= x or y2 <= y:
        return
    _rounded_rectangle(frame, (x, y, x2, y2), BACKGROUND,
                       radius=pill_height // 2, alpha=200 / 255)
    for index, line in enumerate(lines):
        baseline = y + 6 + (index + 1) * line_height - 4
        _centered_text(frame, line, (x + x2) // 2, baseline, 0.58,
                       WHITE, max_text_width)


def draw_help(frame):
    """Draw concise keyboard and confidence guidance in a neutral overlay."""
    height, width = frame.shape[:2]
    lines = ("SPACE: start / pause", "S: screenshot   P: toggle panel",
             "G: Grad-CAM   B: face bars", "M: mirror   L: screen light",
             "Q / Esc: quit", "Low confidence is shown as unsure with its percentage.")
    box_width = min(max(0, width - 12), 500)
    line_height = 24
    box_height = min(max(0, height - 12), line_height * (len(lines) + 1) + 22)
    if box_width < 1 or box_height < 1:
        return
    left, top = max(0, (width - box_width) // 2), max(0, (height - box_height) // 2)
    right, bottom = min(width, left + box_width), min(height, top + box_height)
    _rounded_rectangle(frame, (left, top, right, bottom), PANEL, radius=12, alpha=200 / 255)
    _rounded_rectangle(frame, (left, top, right, bottom), BORDER, radius=12, thickness=1)
    for index, line in enumerate(lines):
        _text(frame, line, left + 14, top + 28 + index * line_height,
              0.43, WHITE, max_width=box_width - 28)
