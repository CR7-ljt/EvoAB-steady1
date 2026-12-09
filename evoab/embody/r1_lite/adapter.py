"""Galaxea R1 Lite System 0 drivers plugged into the uniform embodiment runtime."""

from __future__ import annotations

import base64
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.embody.runtime import (
    ArmSample,
    ArmTopology,
    DispatchRefused,
    DriverReceipt,
    DriverStepCommand,
    RobotEpisodeAdapter,
    RobotSample,
    RobotTopology,
    Workspace,
)
from evoab.envs.protocol.contracts import (
    ArmControlCapabilities,
    CameraDescription,
    FiniteFloat,
    Pose,
    PosePathFailure,
)
from evoab.envs.protocol.snapshots import CameraFrame, image_recording_stride, sniff_image_media_type

from .interface import ARMS, CONTROL_PERIOD_S, MAX_STEP_M, MAX_STEP_RAD, RGB_CAMERAS, arm_joints
from .kinematics import KinematicsConfig, PosePathIK, load_hardware_kinematics


class HardwareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sdk_version: str = Field(min_length=1)
    frame_id: str = Field(min_length=1, max_length=128)
    # Set to an empty string when the SDK omits the frame ID and the operator has verified its frame.
    feedback_frame_id: str | None = None
    scene_topic: str = "/hdas/camera_head/left_raw/image_raw_color/compressed"
    wrist_topics: dict[Literal["left", "right"], str] = Field(default_factory=dict)
    workspace: dict[Literal["left", "right"], Workspace] = Field(default_factory=dict)
    kinematics: KinematicsConfig | None = None
    control_period_s: float = Field(default=CONTROL_PERIOD_S, ge=0.05, le=1, allow_inf_nan=False)
    feedback_timeout_s: float = Field(default=2.0, ge=0.5, le=15, allow_inf_nan=False)
    feedback_max_age_s: float = Field(default=0.3, gt=0, le=1, allow_inf_nan=False)
    max_step_m: float = Field(default=MAX_STEP_M, gt=0, le=0.05, allow_inf_nan=False)
    max_step_rad: float = Field(default=MAX_STEP_RAD, gt=0, le=0.35, allow_inf_nan=False)
    max_episode_steps: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def check_setup(self):
        if self.feedback_timeout_s <= self.control_period_s:
            raise ValueError("The feedback timeout must exceed the control period")
        topics = list(self.camera_topics.values())
        if len(set(topics)) != len(topics) or any(not t.startswith("/") or not t.endswith("/compressed") for t in topics):
            raise ValueError("Use a distinct absolute ROS CompressedImage topic for each camera")
        return self

    @property
    def camera_topics(self) -> dict[str, str]:
        return {"scene": self.scene_topic, **{f"{side}_wrist": topic for side, topic in self.wrist_topics.items()}}


class RobotState(BaseModel):
    """Fresh measured values returned by the SDK worker, in ROS units."""

    model_config = ConfigDict(extra="forbid")
    pose: Pose
    frame_id: str
    joints: list[FiniteFloat] = Field(min_length=6, max_length=6)
    gripper_mm: FiniteFloat = Field(ge=0, le=100)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arms: dict[Literal["left", "right"], RobotState]
    captured_at: FiniteFloat = Field(gt=0)
    images: dict[str, str] = Field(default_factory=dict)


class CameraFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    captured_at: FiniteFloat = Field(gt=0)
    images: dict[str, str] = Field(default_factory=dict)


class Transport(Protocol):
    def request(self, operation: str, **payload) -> dict: ...
    def close(self) -> None: ...


def _decode_frames(images: dict[str, str], names: list[str]) -> dict[str, CameraFrame]:
    if set(images) != set(names):
        raise ValueError("SDK feedback did not include the requested camera set")
    frames = {}
    for name in names:
        raw = base64.b64decode(images[name], validate=True)
        frames[name] = CameraFrame(encoded_rgb=raw, media_type=sniff_image_media_type(raw))
    return frames


class R1LiteMotionDriver:
    """System 0 MotionDriver backed by the isolated Galaxea ROS 2 worker process."""

    def __init__(self, transport: Transport, config: HardwareConfig) -> None:
        self.transport = transport
        self.config = config

    def describe(self) -> RobotTopology:
        radius = max(0.1, self.config.max_step_m / self.config.max_step_rad)
        freq = 1.0 / self.config.control_period_s
        return RobotTopology(
            arms=[
                ArmTopology(
                    name=side,
                    control_frame=self.config.frame_id,
                    grasp_site_description="Galaxea SDK end-effector pose origin.",
                    rotation_radius_m=radius,
                    joint_names=arm_joints(side),
                    control=ArmControlCapabilities(commands=["pose"]),
                    pose_native=True,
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
                if name in self.config.camera_topics
            ],
            control_frequency_hz=freq,
            max_episode_steps=self.config.max_episode_steps,
            physical_hardware=True,
            motion_execution="stepwise",
            max_step_m=self.config.max_step_m,
            max_step_rad=self.config.max_step_rad,
            motion_parameters={
                "max_step_m": self.config.max_step_m,
                "position_tolerance_m": 0.03,
                "orientation_tolerance_rad": 0.1,
            },
            metadata={
                "image_recording_stride": image_recording_stride(freq),
                "normalized_opening_tolerance": 0.05,
                "finish_statuses": ["success", "failure", "give_up"],
                "robot_prompt": (
                    f"Arms use {self.config.frame_id} coordinates in metres and fixed-axis XYZ radians. "
                    f"Each step moves at most {self.config.max_step_m:g} m and {self.config.max_step_rad:g} rad; "
                    "inspect actual_pose and stop_reason before continuing."
                ),
            },
        )

    def _decode_sample(self, data: dict) -> RobotSample:
        feedback = Feedback.model_validate(data)
        frame = self.config.frame_id if self.config.feedback_frame_id is None else self.config.feedback_frame_id
        if set(feedback.arms) != set(ARMS) or any(arm.frame_id != frame for arm in feedback.arms.values()):
            raise ValueError("SDK feedback is missing an arm or uses an unexpected frame")
        return RobotSample(
            arms={
                side: ArmSample(
                    joints=list(arm.joints),
                    pose=arm.pose,
                    gripper=arm.gripper_mm / 100.0,
                    gripper_measured=True,
                )
                for side, arm in feedback.arms.items()
            },
            measured_at=feedback.captured_at,
        )

    def read_state(self, *, fresh: bool = False) -> RobotSample:
        return self._decode_sample(self.transport.request("read", cameras=[], fresh=fresh))

    def execute_step(self, command: DriverStepCommand) -> DriverReceipt:
        payload = {}
        for side, target in command.arms.items():
            if target.pose is None:
                raise DispatchRefused(f"R1 Lite {side} target requires a Cartesian pose")
            payload[side] = {
                "pose": target.pose.model_dump(mode="json"),
                "gripper": target.gripper,
                "send_gripper": target.send_gripper,
            }
        raw = self.transport.request("step", targets=payload, frame_id=command.frame_id)
        sample = self._decode_sample(raw)
        return DriverReceipt(
            dispatched=True,
            accepted=True,
            sample=sample,
            stop_confirmed=None,
            diagnostics={"sdk_feedback": "post_dispatch"},
        )

    def hold_or_stop(self) -> bool:
        return True

    def close(self) -> None:
        self.transport.close()


class R1LiteCameraDriver:
    """Decoupled CameraDriver backed by a dedicated or shared R1 Lite ROS 2 transport."""

    def __init__(self, transport: Transport, config: HardwareConfig, *, dedicated: bool) -> None:
        self.transport = transport
        self.config = config
        self._dedicated = dedicated

    def describe(self) -> list[CameraDescription]:
        return [
            CameraDescription(
                name=name,
                role="scene" if name == "scene" else "wrist",
                has_depth=False,
                has_calibration=False,
            )
            for name in RGB_CAMERAS
            if name in self.config.camera_topics
        ]

    def capture(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        names = [c.name for c in self.describe()] if cameras is None else cameras
        if self._dedicated:
            payload = CameraFeedback.model_validate(self.transport.request("read_cameras", cameras=names))
            return payload.captured_at, _decode_frames(payload.images, names)
        payload = Feedback.model_validate(self.transport.request("read", cameras=names, fresh=False))
        return payload.captured_at, _decode_frames(payload.images, names)

    def close(self) -> None:
        if self._dedicated:
            self.transport.close()


class R1LiteKinematicsModel:
    """Adapts PosePathIK to the shared KinematicsModel protocol."""

    def __init__(self, ik: PosePathIK) -> None:
        self._ik = ik

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        seed = self._ik.seed_from_joints(joints)
        return self._ik.poses(seed)

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        seed = self._ik.seed_from_joints(joints)
        start_poses = self._ik.poses(seed)
        return self._ik.check_path(waypoints, seed, start_poses, check_self_collision=True)

    def check_step(
        self, joints: dict[str, list[float]], targets: dict[str, Pose], start_poses: dict[str, Pose],
    ) -> PosePathFailure | None:
        seed = self._ik.seed_from_joints(joints)
        return self._ik.check_path([targets], seed, start_poses, check_self_collision=False)


class R1LiteHardware(RobotEpisodeAdapter):
    """Physical R1 Lite episode adapter built on the shared RobotEpisodeAdapter."""

    def __init__(
        self,
        transport: Transport,
        config: HardwareConfig,
        *,
        episode_id: str,
        task: str,
        instruction: str,
        camera_transport: Transport | None = None,
        allow_motion: bool = True,
    ) -> None:
        self.config = config
        driver = R1LiteMotionDriver(transport, config)
        cameras = (
            R1LiteCameraDriver(camera_transport, config, dedicated=True)
            if camera_transport is not None
            else R1LiteCameraDriver(transport, config, dedicated=False)
        )
        kinematics = None
        if config.kinematics is not None:
            model = config.kinematics
            ik = load_hardware_kinematics(
                model.urdf,
                model.base_link,
                model.tip_links,
                {side: arm_joints(side) for side in ARMS},
                model.guards,
                capsule_self_collision=model.capsule_self_collision,
            )
            kinematics = R1LiteKinematicsModel(ik)
        super().__init__(
            driver,
            episode_id=episode_id,
            task=task,
            instruction=instruction,
            kinematics=kinematics,
            cameras=cameras,
            workspace=config.workspace,
            feedback_max_age_s=None,
            identity_metadata={"sdk_version": config.sdk_version},
            allow_motion=allow_motion,
            verify_fk_on_init=True,
        )
        if camera_transport is None:
            # Shared transport shares the owner thread with motion calls.
            self.__dict__.pop("capture_cameras", None)


__all__ = [
    "CameraFeedback",
    "DispatchRefused",
    "Feedback",
    "HardwareConfig",
    "R1LiteCameraDriver",
    "R1LiteHardware",
    "R1LiteKinematicsModel",
    "R1LiteMotionDriver",
    "RobotState",
    "Transport",
    "Workspace",
]
