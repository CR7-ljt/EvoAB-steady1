"""OpenArm pose-path validation from explicit state and targets."""

import math

from evoab.envs.protocol.contracts import Pose, PosePathFailure


def pose_matches(actual: Pose, target: Pose, position_tolerance: float, orientation_tolerance: float) -> bool:
    dot = abs(sum(a * b for a, b in zip(actual.quaternion, target.quaternion)))
    return (math.dist(actual.position, target.position) <= position_tolerance
            and 2 * math.acos(min(1.0, dot)) <= orientation_tolerance)


def _check_path(side: str, joints: list[float], targets: list[Pose]) -> PosePathFailure | None:
    """Check successive IK solutions in arm_origin using the execution solver."""
    from robot_runtime.openarm_ik import fk, step

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError("OpenArm pose-path validation requires seven finite arm joints")
    for index, target in enumerate(targets):
        joints = step(side, joints, (*target.position, *target.quaternion))
        actual = fk(side, joints)
        if not all(map(math.isfinite, actual)) or not pose_matches(
                Pose(position=actual[:3], quaternion=actual[3:]), target, 0.005, 0.05):
            return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
    return None


class OpenArmKinematics:
    def __init__(self, side: str):
        if side not in {"left", "right"}:
            raise ValueError("OpenArm side must be left or right")
        self.side = side

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        active_arm = {self.side}
        if joints.keys() != active_arm or any(point.keys() != active_arm for point in waypoints):
            raise ValueError("Joint state and each waypoint must contain the configured OpenArm arm")
        return _check_path(self.side, joints[self.side], [point[self.side] for point in waypoints])
