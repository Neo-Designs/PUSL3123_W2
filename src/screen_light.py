"""Use the laptop screen as a lamp when a face is too dark to classify well."""
import time

import cv2
import numpy as np

DARK_FACE = 80             # mean grey level (0-255); training faces average about 130
DARK_SECONDS = 1.0         # a short shadow does not count as a dark room


def set_brightness(level):
    """Set the display brightness in per cent and return the old value, or None if not possible.

    It needs the optional package screen-brightness-control, and external monitors often refuse.
    """
    try:
        import screen_brightness_control as control
        old = control.get_brightness(display=0)
        control.set_brightness(level, display=0)
        return old[0] if isinstance(old, list) else old
    except Exception:                          # a missing package or driver must not stop the app
        return None


class ScreenLight:
    """Shows the video, either in a normal window or in the middle of a white full screen."""

    def __init__(self, window, size=(1920, 1080)):
        self.window, self.size = window, size
        self.on, self.old_brightness, self.dark_since = False, None, None

    def is_dark(self, level):
        """True once the face has been darker than DARK_FACE for DARK_SECONDS."""
        if level is None or level >= DARK_FACE:
            self.dark_since = None
            return False
        self.dark_since = self.dark_since or time.perf_counter()
        return time.perf_counter() - self.dark_since >= DARK_SECONDS

    def switch(self, on):
        if on == self.on:
            return
        self.on = on
        cv2.destroyWindow(self.window)         # the two states need different window types
        if on:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(self.window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self.old_brightness = set_brightness(100)
        else:
            self.restore()

    def restore(self):
        """Give the display its earlier brightness back."""
        if self.old_brightness is not None:
            set_brightness(self.old_brightness)
            self.old_brightness = None

    def show(self, frame):
        if self.on:
            width, height = self.size
            scale = min(0.5 * width / frame.shape[1], 0.6 * height / frame.shape[0])
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
            canvas = np.full((height, width, 3), 255, np.uint8)
            canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
            frame = canvas
        cv2.imshow(self.window, frame)
