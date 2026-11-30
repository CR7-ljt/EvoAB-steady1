"""Control and observation contracts of the Galaxea SDK pose bridge."""

import math

from evoab.envs.protocol.contracts import (
    ActionCommand, ArmCommand, ArmControlCapabilities, ArmDescription, CameraDescription,
    EnvironmentDescription, HoldTarget, Pose, PoseCommand, RequestRejected,
)

ARMS = ("left", "right")
CONTROL_PERIOD_S = 0.1
MAX_STEP_M = 0.025
MAX_STEP_RAD = 0.15


def arm_joints(side: str) -> list[str]:
    return [f"{side}_arm_joint{i}" for i in range(1, 7)]


def within_pose_step(measured: Pose, target: Pose, max_step_m: float, max_step_rad: float) -> bool:
    dot = abs(sum(x * y for x, y in zip(measured.quaternion, target.quaternion)))
    return (math.dist(measured.position, target.position) <= max_step_m
            and 2 * math.acos(min(1.0, dot)) <= max_step_rad)


def robot_description(*, frame: str, period_s: float, max_steps: int, max_step_m: float,
                      max_step_rad: float, physical_hardware: bool) -> EnvironmentDescription:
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
        cameras=[CameraDescription(name="scene", has_depth=False, has_calibration=False)],
        control_frequency_hz=1 / period_s,
        max_episode_steps=max_steps,
        metadata={
            "physical_hardware": physical_hardware,
            "normalized_opening_tolerance": 0.05,
            "finish_statuses": ["success", "failure", "give_up"],
            "motion_profiles": {
                profile: {
                    "max_step_m": min(max_step_m * 0.8, increment),
                    "position_tolerance_m": position_tolerance,
                    "orientation_tolerance_rad": orientation_tolerance,
                }
                for profile, increment, position_tolerance, orientation_tolerance in (
                    ("standard", 0.025, 0.02, 0.10),
                    ("approach", 0.018, 0.015, 0.08),
                    ("precision", 0.006, 0.005, 0.05),
                )
            },
        },
    )


def validate_pose_commands(commands: list[ActionCommand], mode: str) -> list[PoseCommand]:
    if mode != "pose":
        raise RequestRejected("The Galaxea SDK bridge accepts native pose control")
    validated = []
    for command in commands:
        if (not isinstance(command, PoseCommand) or command.solver != "native"
                or set(command.arms) != set(ARMS)):
            raise RequestRejected("Supply exactly one native pose target per arm")
        for target in command.arms.values():
            if not isinstance(target, (ArmCommand, HoldTarget)):
                raise RequestRejected("Joint targets are unavailable in SDK pose control mode")
        validated.append(command)
    return validated
