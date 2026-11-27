"""Turns noisy per-frame detections into steady "I see a ..." events."""

from collections import Counter, deque


class Announcer:
    """A label is announced once it shows up in enough of the recent frames, and
    announced again only after it has been gone for the same number of frames."""

    def __init__(self, window=10, needed=6):
        self.window = window
        self.needed = needed
        self.recent_frames = deque(maxlen=window)
        self.visible = set()

    def update(self, labels_in_frame):
        """Feed the labels seen in one frame. Returns (newly_seen, just_left) label lists."""
        self.recent_frames.append(set(labels_in_frame))
        counts = Counter(label for frame in self.recent_frames for label in frame)
        now_visible = {label for label, count in counts.items() if count >= self.needed}
        newly_seen = sorted(now_visible - self.visible)
        just_left = sorted(label for label in self.visible if counts[label] == 0)
        self.visible = (self.visible | set(newly_seen)) - set(just_left)
        return newly_seen, just_left
