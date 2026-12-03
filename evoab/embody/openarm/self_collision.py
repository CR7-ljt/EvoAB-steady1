"""Sampled self-clearance for the rigid links of one OpenArm 2.0 arm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from evoab.embody.capsule_geometry import segment_distance

# Metres, link-local. Capsules enclose the collision STL vertices in
# enactic/openarm_description at e36b9fda795ecaad8c0ef8c71a34f2fd4dd9f532.
# The base and link transforms use the same seven hinges as the native IK.
_RIGHT_CAPSULES = (
    ("base_link", (-0.0000614, -0.0312497, -0.0202048), (-0.0000614, -0.0312497, 0.0201205), 0.058023),
    ("link1", (0.001162, -0.0608773, -0.0000098), (0.001162, -0.0361598, -0.0000098), 0.058659),
    ("link2", (-0.0069001, -0.0000397, -0.0296535), (-0.0069001, -0.0000397, 0.0002423), 0.055857),
    ("link3", (-0.0037426, -0.0000164, -0.1529664), (-0.0037426, -0.0000164, -0.0262685), 0.044315),
    ("link4", (-0.0050258, 0.0000307, -0.0660407), (-0.0050258, 0.0000307, -0.0003922), 0.051843),
    ("link5", (-0.0000992, 0.0000119, -0.1021251), (-0.0000992, 0.0000119, -0.0321652), 0.04529),
    ("link6", (0.0011962, -0.0052168, 0.0005001), (0.0011962, 0.0052083, 0.0005001), 0.03933),
    ("ee_base_link", (0.0066098, -0.0156927, -0.0750818), (0.0066098, 0.0164437, -0.0750818), 0.05228),
)
_MIRRORED_LINKS = {"base_link", "link1", "link2", "link5", "link6", "ee_base_link"}
# These close-neighbour envelopes overlap in the nominal home pose:
# base/shoulder, shoulder/upper arm, and forearm/gripper across the wrist.
_NEIGHBOUR_ENVELOPE_EXCLUSIONS = {("base_link", "link2"), ("link1", "link3"), ("link5", "ee_base_link")}
_MAX_SAMPLE_DELTA_RAD = 0.05


@dataclass(frozen=True)
class SelfCollision:
    links: tuple[str, str]
    clearance_m: float
    segment_fraction: float


def _axis_matrix(axis: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = axis
    vector = np.asarray(axis, dtype=float)
    return np.outer(vector, vector), np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class OpenArmSelfCollision:
    def __init__(self, side: str):
        from robot_runtime.openarm_ik import arm

        model = arm(side)
        self._hinges = tuple((np.asarray(hinge.origin), *_axis_matrix(hinge.axis)) for hinge in model.hinges)
        self._names = tuple(f"openarm_{side}_{name}" for name, *_ in _RIGHT_CAPSULES)
        self._endpoints = np.asarray([(start, end) for _, start, end, _ in _RIGHT_CAPSULES])
        if side == "left":
            for index, (name, *_) in enumerate(_RIGHT_CAPSULES):
                if name in _MIRRORED_LINKS:
                    self._endpoints[index, :, 1] *= -1
        self._radii = tuple(radius for _, _, _, radius in _RIGHT_CAPSULES)
        self._identity = np.eye(3)
        links = tuple(name for name, *_ in _RIGHT_CAPSULES)
        self._pairs = tuple(
            (a, b) for a, name in enumerate(links) for b in range(a + 2, len(links))
            if (name, links[b]) not in _NEIGHBOUR_ENVELOPE_EXCLUSIONS
        )

    def _placed_endpoints(self, joints: np.ndarray) -> np.ndarray:
        rotation, translation = self._identity, np.zeros(3)
        endpoints = np.empty_like(self._endpoints)
        endpoints[0] = self._endpoints[0]
        for index, ((offset, outer, cross), angle) in enumerate(zip(self._hinges, joints), 1):
            translation = translation + rotation @ offset
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = rotation @ (cosine * self._identity + (1 - cosine) * outer + sine * cross)
            endpoints[index] = self._endpoints[index] @ rotation.T + translation
        return endpoints

    def check_segment(self, start: Sequence[float], end: Sequence[float]) -> SelfCollision | None:
        """Return the first sampled interference, including the segment endpoints."""
        initial, target = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        delta = target - initial
        intervals = max(1, math.ceil(float(np.max(np.abs(delta))) / _MAX_SAMPLE_DELTA_RAD))
        for index in range(intervals + 1):
            fraction = index / intervals
            endpoints = self._placed_endpoints(initial + fraction * delta)
            for a, b in self._pairs:
                gap = segment_distance(*endpoints[a], *endpoints[b]) - self._radii[a] - self._radii[b]
                if gap <= 0:
                    return SelfCollision((self._names[a], self._names[b]), gap, fraction)
        return None
