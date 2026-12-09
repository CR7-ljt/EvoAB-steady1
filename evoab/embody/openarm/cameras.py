"""Decoupled CameraDriver for physical OpenArm cameras (OpenCV/V4L2 and Stereolabs ZED)."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from evoab.envs.protocol.contracts import CameraDescription, RequestRejected
from evoab.envs.protocol.snapshots import CameraFrame


class OpenArmCameraConfig(BaseModel):
    """Configuration for one physical RGB camera attached to the OpenArm host."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="scene", min_length=1)
    role: Literal["scene", "wrist"] = "scene"
    backend: Literal["opencv", "zed"] = "opencv"
    device_index: int = Field(default=0, ge=0)
    serial_number: int | None = None
    width: int = Field(default=640, ge=160)
    height: int = Field(default=480, ge=120)
    fps: int = Field(default=30, ge=1, le=120)
    enable_depth: bool = False


class _OpenCVCamera:
    def __init__(self, config: OpenArmCameraConfig) -> None:
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(config.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCV camera device {config.device_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        self._cap.set(cv2.CAP_PROP_FPS, config.fps)

    def read(self) -> CameraFrame:
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise RuntimeError("Failed to read RGB frame from OpenCV camera")
        rgb = np.ascontiguousarray(self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB))
        return CameraFrame(rgb=rgb)

    def close(self) -> None:
        self._cap.release()


class _ZedCamera:
    def __init__(self, config: OpenArmCameraConfig) -> None:
        import pyzed.sl as sl

        self._sl = sl
        self._zed = sl.Camera()
        params = sl.InitParameters()
        params.camera_fps = config.fps
        params.depth_mode = sl.DEPTH_MODE.ULTRA if config.enable_depth else sl.DEPTH_MODE.NONE
        params.coordinate_units = sl.UNIT.METER
        if config.serial_number is not None:
            params.set_from_serial_number(config.serial_number)
        status = self._zed.open(params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open Stereolabs ZED camera: {status}")
        self._enable_depth = config.enable_depth
        self._image = sl.Mat()
        self._depth = sl.Mat() if config.enable_depth else None
        self._runtime = sl.RuntimeParameters()

    def read(self) -> CameraFrame:
        status = self._zed.grab(self._runtime)
        if status != self._sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to grab ZED frame: {status}")
        self._zed.retrieve_image(self._image, self._sl.VIEW.LEFT)
        bgra = self._image.get_data()
        rgb = np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])
        depth_m = None
        if self._enable_depth and self._depth is not None:
            self._zed.retrieve_measure(self._depth, self._sl.MEASURE.DEPTH)
            d = np.array(self._depth.get_data(), dtype=np.float32, copy=True)
            d[~np.isfinite(d)] = 0.0
            depth_m = np.ascontiguousarray(d)
        return CameraFrame(rgb=rgb, depth_m=depth_m)

    def close(self) -> None:
        self._zed.close()


class OpenArmCameraDriver:
    """Thread-safe CameraDriver managing one or more OpenArm host cameras."""

    def __init__(self, configs: Sequence[OpenArmCameraConfig]) -> None:
        names = [cfg.name for cfg in configs]
        if len(names) != len(set(names)):
            raise ValueError("Camera names must be unique")
        self._configs = tuple(configs)
        self._lock = threading.Lock()
        self._readers: dict[str, Any] = {}
        try:
            for cfg in self._configs:
                self._readers[cfg.name] = _OpenCVCamera(cfg) if cfg.backend == "opencv" else _ZedCamera(cfg)
        except BaseException:
            self.close()
            raise

    def describe(self) -> list[CameraDescription]:
        return [
            CameraDescription(name=cfg.name, role=cfg.role, has_depth=cfg.enable_depth, has_calibration=False)
            for cfg in self._configs
        ]

    def capture(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        selected = [cfg.name for cfg in self._configs] if cameras is None else cameras
        unknown = set(selected) - set(self._readers)
        if unknown:
            raise RequestRejected(f"Unknown OpenArm camera(s): {', '.join(sorted(unknown))}")
        with self._lock:
            frames = {name: self._readers[name].read() for name in selected}
            captured_at = time.time()
        return captured_at, frames

    def close(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                try:
                    reader.close()
                except Exception:  # noqa: BLE001 - close remaining cameras
                    pass
            self._readers.clear()
