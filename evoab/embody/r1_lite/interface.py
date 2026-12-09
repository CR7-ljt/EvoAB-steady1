"""Control and observation contracts of the Galaxea SDK pose bridge."""

from collections.abc import Collection

from evoab.embody.runtime.contracts import (
    rejected_ik_step,
    same_pose,
    select_cameras,
    within_pose_step,
)
from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    HoldTarget,
    PoseCommand,
    RequestRejected,
)
from evoab.envs.protocol.snapshots import image_recording_stride

ARMS = ("left", "right")
RGB_CAMERAS = ("scene", "left_wrist", "right_wrist")
CONTROL_PERIOD_S = 0.1
MAX_STEP_M = 0.025
MAX_STEP_RAD = 0.15


def arm_joints(side: str) -> list[str]:
    return [f"{side}_arm_joint{i}" for i in range(1, 7)]


def validate_path_start(start: EnvironmentState, measured: EnvironmentState) -> None:
    if start.arms.keys() != measured.arms.keys() or any(len(arm.joints) != 6 for arm in start.arms.values()):
        raise RequestRejected("The pose path start must include measured poses and joints for both arms")
    for side, arm in measured.arms.items():
        before = start.arms[side]
        if (
            not within_pose_step(before.control_pose, arm.control_pose, 0.001, 0.01)
            or any(abs(x - y) > 0.01 for x, y in zip(before.joints, arm.joints))
        ):
            raise RequestRejected(f"The {side} arm moved since the pose path start was measured")


def robot_description(
    *,
    frame: str,
    period_s: float,
    max_steps: int,
    max_step_m: float,
    max_step_rad: float,
    physical_hardware: bool,
    cameras: Collection[str],
) -> EnvironmentDescription:
    # The planner uses the same bounds as the hardware adapter for individual waypoints.
    radius = max(0.1, max_step_m / max_step_rad)
    return EnvironmentDescription(
        arms=[
            ArmDescription(
                name=side,
                control_frame=frame,
                grasp_site_description="Galaxea SDK end-effector pose origin.",
                rotation_radius_m=radius,
                joint_names=arm_joints(side),
                control=ArmControlCapabilities(commands=["pose"]),
            )
            for side in ARMS
        ],
        cameras=[
            CameraDescription(
                name=name,
                role="scene" if name == "scene" else "wrist",
                has_depth=False,
                has_calibration=False,
            )
            for name in RGB_CAMERAS
            if name in cameras
        ],
        control_frequency_hz=1 / period_s,
        max_episode_steps=max_steps,
        metadata={
            "physical_hardware": physical_hardware,
            "image_recording_stride": image_recording_stride(1 / period_s),
            "normalized_opening_tolerance": 0.05,
            "finish_statuses": ["success", "failure", "give_up"],
            "motion_parameters": {
                "max_step_m": max_step_m,
                "position_tolerance_m": 0.03,
                "orientation_tolerance_rad": 0.1,
            },
            "robot_prompt": (
                f"Arms use {frame} coordinates in metres and fixed-axis XYZ radians. "
                f"Each step moves at most {max_step_m:g} m and {max_step_rad:g} rad; "
                "inspect actual_pose and stop_reason before continuing."
            ),
        },
    )


def validate_pose_commands(commands: list[ActionCommand], mode: str) -> list[PoseCommand]:
    if mode != "pose":
        raise RequestRejected("R1 Lite accepts native pose commands")
    validated = []
    for command in commands:
        if not isinstance(command, PoseCommand) or command.solver != "native":
            raise RequestRejected("R1 Lite accepts native PoseCommand values")
        if set(command.arms) != set(ARMS):
            raise RequestRejected("Supply one pose target for both left and right arms")
        if any(not isinstance(target, (ArmCommand, HoldTarget)) for target in command.arms.values()):
            raise RequestRejected("Pose commands accept ArmCommand or HoldTarget for each arm")
        validated.append(command)
    return validated


__all__ = [
    "ARMS",
    "CONTROL_PERIOD_S",
    "MAX_STEP_M",
    "MAX_STEP_RAD",
    "RGB_CAMERAS",
    "arm_joints",
    "rejected_ik_step",
    "robot_description",
    "same_pose",
    "select_cameras",
    "validate_path_start",
    "validate_pose_commands",
    "within_pose_step",
]
