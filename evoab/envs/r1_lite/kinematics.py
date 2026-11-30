"""Fixed-base serial arm kinematics for R1 Lite pose-path checks."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from evoab.envs.protocol.contracts import Pose, PosePathFailure, RequestRejected
from evoab.tools.gripper.pose import quaternion_multiply, rpy_to_quaternion


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


@dataclass(frozen=True)
class KinematicArm:
    qpos: np.ndarray
    limits: np.ndarray
    # Successive base-to-joint and joint-to-tip offsets, all in the zero-pose base frame.
    offsets: np.ndarray
    axes: np.ndarray
    tip_quaternion: np.ndarray

    @classmethod
    def from_reference(
        cls, qpos: ArrayLike, limits: ArrayLike, anchors: ArrayLike, axes: ArrayLike,
        tip_position: ArrayLike, tip_quaternion: ArrayLike,
    ) -> KinematicArm:
        points = np.vstack((np.zeros(3), anchors, tip_position))
        return cls(np.asarray(qpos, dtype=int), np.asarray(limits, dtype=float), np.diff(points, axis=0),
                   np.asarray(axes, dtype=float), np.asarray(tip_quaternion, dtype=float))

    def forward(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        axes = np.empty_like(self.axes)
        anchors = np.empty_like(self.axes)
        for i, (axis, angle) in enumerate(zip(self.axes, joints, strict=True)):
            rotation = _rotation_matrix(orientation)
            position += rotation @ self.offsets[i]
            anchors[i] = position
            axes[i] = rotation @ axis
            half = angle / 2
            orientation = quaternion_multiply(orientation, np.r_[math.cos(half), math.sin(half) * axis])
        position += _rotation_matrix(orientation) @ self.offsets[-1]
        return position, quaternion_multiply(orientation, self.tip_quaternion), anchors, axes


class PosePathIK:
    def __init__(self, reference: np.ndarray, arms: dict[str, KinematicArm]):
        self.reference = reference.copy()
        self.arms = arms

    def seed_from_joints(self, joints: dict[str, list[float]]) -> np.ndarray:
        seed = self.reference.copy()
        for side, arm in self.arms.items():
            seed[arm.qpos] = joints[side]
        return seed

    def poses(self, seed: np.ndarray) -> dict[str, Pose]:
        poses = {}
        for side, arm in self.arms.items():
            position, orientation, _, _ = arm.forward(seed[arm.qpos])
            poses[side] = Pose(position=position, quaternion=orientation)
        return poses

    def solve(self, arm: KinematicArm, pose: Pose, *, seed: np.ndarray) -> np.ndarray | None:
        lower, upper = arm.limits.T
        joints = np.clip(seed[arm.qpos], lower, upper)
        for _ in range(100):
            position, orientation, anchors, axes = arm.forward(joints)
            translation = pose.position - position
            delta = quaternion_multiply(pose.quaternion, orientation * [1, -1, -1, -1])
            if delta[0] < 0:
                delta = -delta
            sine = np.linalg.norm(delta[1:])
            angle = 2 * math.atan2(sine, delta[0])
            if np.linalg.norm(translation) < 0.001 and angle < 0.01:
                return joints
            rotation = delta[1:] * (angle / sine if sine else 2.0)
            jac = np.vstack((np.cross(axes, position - anchors).T, 0.2 * axes.T))
            error = np.r_[translation, 0.2 * rotation]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            joints = np.clip(joints + np.clip(step, -0.15, 0.15), lower, upper)
        return None

    def check_path(self, waypoints: list[dict[str, Pose]], seed: np.ndarray) -> PosePathFailure | None:
        for index, waypoint in enumerate(waypoints):
            if waypoint.keys() != self.arms.keys():
                raise RequestRejected("Each pose waypoint must include both arms")
            next_seed = seed.copy()
            for side, arm in self.arms.items():
                joints = self.solve(arm, waypoint[side], seed=seed)
                if joints is None:
                    return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
                if np.any(joints < arm.limits[:, 0]) or np.any(joints > arm.limits[:, 1]):
                    return PosePathFailure(arm=side, waypoint_index=index, reason="joint_limits")
                next_seed[arm.qpos] = joints
            seed = next_seed
        return None


def _vector(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attribute, default)
    values = np.array([float(item) for item in raw.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}")
    return values


def load_hardware_kinematics(
    urdf: Path,
    base_link: str,
    tip_links: dict[str, str],
    joint_names: dict[str, list[str]],
) -> PosePathIK:
    """Read the rigid mounts, revolute axes and SDK tip frames from an expanded URDF."""
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base_link not in links or not set(tip_links.values()) <= links:
        raise ValueError("The kinematics URDF must define the configured base and tip links")
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    arms = {}
    offset = 0
    for side, tip_link in tip_links.items():
        chain = {}
        child = tip_link
        while child != base_link:
            if child in chain or child not in by_child or child not in links:
                raise ValueError(f"The {side} tip must descend from the configured base in the kinematics URDF")
            joint = by_child[child]
            chain[child] = joint
            child = joint.find("parent").attrib["link"]
        active = [joint for joint in reversed(chain.values()) if joint.attrib["type"] != "fixed"]
        if ([joint.attrib["name"] for joint in active] != joint_names[side]
                or any(joint.attrib["type"] != "revolute" or joint.find("mimic") is not None for joint in active)):
            raise ValueError(f"The {side} tip chain must contain the six SDK arm joints in order, with fixed mounts")

        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        anchors, axes, limits = [], [], []
        for joint in reversed(chain.values()):
            origin = joint.find("origin")
            position = position + _rotation_matrix(orientation) @ _vector(origin, "xyz", "0 0 0")
            orientation = quaternion_multiply(orientation, rpy_to_quaternion(_vector(origin, "rpy", "0 0 0")))
            if joint.attrib["type"] == "fixed":
                continue
            axis = _vector(joint.find("axis"), "xyz", "1 0 0")
            length = np.linalg.norm(axis)
            if length == 0:
                raise ValueError(f"The {side} joint {joint.attrib['name']} has a zero axis")
            limit = joint.find("limit")
            if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            anchors.append(position)
            axes.append(_rotation_matrix(orientation) @ (axis / length))
            limits.append((lower, upper))
        qpos = np.arange(offset, offset + len(active))
        arms[side] = KinematicArm.from_reference(qpos, limits, anchors, axes, position, orientation)
        offset += len(active)
    return PosePathIK(np.zeros(offset), arms)
