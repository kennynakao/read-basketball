"""Torso color features for online association."""
import re

import cv2
import numpy as np


def jersey_signature(image, box):
    """Median Lab color and chroma histogram from the inner upper torso."""
    x, y, w, h = box
    height, width = image.shape[:2]
    torso = image[int((y + h * 0.23) * height):int((y + h * 0.53) * height),
                  int((x + w * 0.26) * width):int((x + w * 0.74) * width)]
    if torso.size < 12:
        return None, None
    lab = cv2.cvtColor(torso.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    color = np.median(lab, axis=0)
    histogram = np.histogramdd(lab, bins=(6, 5, 5),
                               range=((0, 101), (-110, 110), (-110, 110)))[0].ravel()
    histogram /= max(histogram.sum(), 1)
    return color, histogram


class TeamColors:
    def __init__(self, config):
        self.palettes = {}
        for team, colors in config.get("teamColors", {}).items():
            if team not in {"A", "B"} or not isinstance(colors, list) or not colors:
                raise ValueError('teamColors expects non-empty arrays of hexadecimal colors keyed A and B')
            for color in colors:
                if not isinstance(color, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
                    raise ValueError(f"Invalid team color {color!r}")
            rgb = [[int(color[i:i+2], 16) for i in (1, 3, 5)] for color in colors]
            self.palettes[team] = cv2.cvtColor(np.array([rgb], np.float32) / 255, cv2.COLOR_RGB2Lab)[0]
        self.threshold = config.get("teamColorDistance", 29)
        if not 0 < self.threshold <= 100:
            raise ValueError("teamColorDistance must be above 0 and at most 100")

    def score(self, color):
        if color is None or not self.palettes:
            return "unknown"
        distances = sorted((float(np.linalg.norm((palette - color) * [0.75, 1, 1], axis=1).min()), team)
                           for team, palette in self.palettes.items())
        distance, team = distances[0]
        if distance > self.threshold or (len(distances) > 1 and distances[1][0] - distance < 9):
            return "unknown"
        return team
