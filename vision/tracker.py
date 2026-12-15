"""Associate YOLO observations across sampled frames and resolve jersey votes."""
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


def foot(box):
    return np.array([box[0] + box[2] / 2, box[1] + box[3]])


def overlap(a, b):
    top_left = np.maximum(a[:2], b[:2])
    bottom_right = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    intersect = np.maximum(bottom_right - top_left, 0).prod()
    union = a[2:].prod() + b[2:].prod() - intersect
    return intersect / max(union, 1e-6)


@dataclass
class Observation:
    bbox: np.ndarray
    confidence: float
    color: Optional[np.ndarray]
    histogram: Optional[np.ndarray]
    team: str


@dataclass
class Track:
    id: int
    observation: Observation
    time: float
    hits: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    votes: Counter = field(default_factory=Counter)
    colors: Optional[np.ndarray] = None
    histogram: Optional[np.ndarray] = None

    @property
    def team(self):
        ranked = self.votes.most_common(2)
        if not ranked:
            return "unknown"
        best, weight = ranked[0]
        if len(ranked) > 1 and weight < ranked[1][1] * 1.45:
            return "unknown"
        return best

    def predict(self, time):
        box = self.observation.bbox.copy()
        box[:2] += self.velocity * min(time - self.time, 0.55)
        return box

    def record(self, observation, time):
        if self.hits:
            delta = (foot(observation.bbox) - foot(self.observation.bbox)) / max(time - self.time, 0.01)
            self.velocity = self.velocity * 0.45 + delta * 0.55
        self.observation = observation
        self.time = time
        self.hits += 1
        if observation.team != "unknown":
            self.votes[observation.team] += observation.confidence
        if observation.color is not None and observation.confidence >= 0.22:
            weight = 0.22 if self.colors is not None else 1
            self.colors = observation.color * weight + (self.colors if self.colors is not None else 0) * (1 - weight)
            self.histogram = (observation.histogram * weight
                              + (self.histogram if self.histogram is not None else 0) * (1 - weight))


BLOCKED = 1e3


def matching_cost(track, obs, time, strong):
    prediction = track.predict(time)
    size = max(prediction[3], obs.bbox[3])
    gap = time - track.time
    gate = max(0.025, size * (0.48 + 0.55 * gap) + 0.025 * gap)
    distance = float(np.linalg.norm(foot(prediction) - foot(obs.bbox)))
    height_change = abs(np.log(obs.bbox[3] / prediction[3]))
    if distance > gate or height_change > 0.86:
        return BLOCKED
    score = 0.55 * distance / gate + 0.35 * (1 - overlap(prediction, obs.bbox)) + 0.10 * height_change
    if track.colors is not None and obs.color is not None:
        color_change = min(1.5, float(np.linalg.norm(track.colors - obs.color)) / 55)
        histogram_change = 1 - float(np.sqrt(track.histogram * obs.histogram).sum())
        score = score * 0.78 + 0.14 * color_change + 0.08 * histogram_change
    if strong and track.hits >= 3 and track.team != "unknown" and obs.team != "unknown" and track.team != obs.team:
        score += 0.24
    return score + min(0.12, gap * 0.09)


def assign(tracks, observations, time, strong):
    if not tracks or not observations:
        return [], tracks, observations
    scores = np.array([[matching_cost(track, detection, time, strong) for detection in observations]
                       for track in tracks])
    # One private no-match slot per track keeps costly links from blocking valid links.
    margin = 0.91 if strong else 0.70
    costs = np.column_stack((scores, np.full((len(tracks), len(tracks)), margin)))
    rows, columns = linear_sum_assignment(costs)
    indices = [(i, j) for i, j in zip(rows, columns) if j < len(observations) and scores[i, j] < margin]
    matched_tracks, matched_observations = {i for i, _ in indices}, {j for _, j in indices}
    return ([(tracks[i], observations[j]) for i, j in indices],
            [t for i, t in enumerate(tracks) if i not in matched_tracks],
            [o for j, o in enumerate(observations) if j not in matched_observations])


class Tracker:
    def __init__(self, spawn_threshold, max_gap=0.65):
        self.spawn_threshold = spawn_threshold
        self.max_gap = max_gap
        self.active = []
        self.next_id = 1

    def update(self, observations, time):
        self.active = [track for track in self.active if time - track.time <= self.max_gap]
        high = [d for d in observations if d.confidence >= self.spawn_threshold]
        low = [d for d in observations if d.confidence < self.spawn_threshold]
        matched, remaining_tracks, unmatched = assign(self.active, high, time, strong=True)
        recent = [track for track in remaining_tracks if track.hits >= 2 and time - track.time <= 0.3]
        recovered, _, _ = assign(recent, low, time, strong=False)
        observed = []
        for track, detection in matched + recovered:
            track.record(detection, time)
            observed.append(track)
        for detection in unmatched:
            track = Track(self.next_id, detection, time)
            self.next_id += 1
            track.record(detection, time)
            self.active.append(track)
            observed.append(track)
        return sorted(observed, key=lambda track: track.id)

