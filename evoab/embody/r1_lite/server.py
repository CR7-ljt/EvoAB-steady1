"""Serve one R1 Lite hardware episode through the uniform embodiment runtime."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import threading
import time
import tomllib

from evoab.embody.r1_lite import HARDWARE
from evoab.embody.runtime import run_episode_server

from .adapter import DispatchRefused, HardwareConfig, R1LiteHardware


class RosProcess:
    """Run the SDK Python separately from EvoAB's Python interpreter."""

    def __init__(
        self,
        python: Path,
        config: HardwareConfig,
        *,
        motion: bool,
        cameras_only: bool = False,
        camera_topics: dict[str, str] | None = None,
    ) -> None:
        topics = config.camera_topics if camera_topics is None else camera_topics
        command = [
            str(python),
            str(Path(__file__).with_name("ros2_worker.py")),
            "--camera-topics",
            json.dumps(topics),
            "--period",
            str(config.control_period_s),
            "--timeout",
            str(config.feedback_timeout_s),
            "--max-age",
            str(config.feedback_max_age_s),
        ]
        if motion:
            command.append("--motion")
        if cameras_only:
            command.append("--cameras-only")
        self.timeout = config.feedback_timeout_s + 5
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, "RCUTILS_LOGGING_USE_STDOUT": "0"},
        )

    def request(self, operation: str, **payload) -> dict:
        with self._lock:
            proc = self.process
            try:
                data = json.dumps({"operation": operation, **payload}, allow_nan=False).encode() + b"\n"
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(data)
                proc.stdin.flush()
                timeout_at = time.monotonic() + self.timeout
                response = bytearray()
                while not response.endswith(b"\n"):
                    remaining = timeout_at - time.monotonic()
                    if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                        raise TimeoutError("ROS worker response timed out")
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError("ROS worker exited")
                    response.extend(chunk)
                    if len(response) > 16 * 1024 * 1024:
                        raise RuntimeError("ROS worker response exceeds 16 MiB")
                decoded = json.loads(response)
                if not isinstance(decoded, dict) or not ("error" in decoded or isinstance(decoded.get("data"), dict)):
                    raise ValueError("Invalid ROS worker response envelope")
            except (OSError, RuntimeError, ValueError) as error:
                self.close()
                raise RuntimeError(f"ROS worker communication failed: {error}") from error
            if "error" in decoded:
                message = decoded["error"]
                if operation == "step" and decoded.get("dispatched") is False:
                    raise DispatchRefused(message)
                raise RuntimeError(message)
            return decoded["data"]

    def close(self) -> None:
        proc = self.process
        assert proc.stdin is not None and proc.stdout is not None
        if not proc.stdin.closed:
            proc.stdin.close()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def main(argv: list[str] | None = None) -> None:
    def _add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--ros-python", type=Path, default=Path("/usr/bin/python3"))

    def _build(args: argparse.Namespace) -> R1LiteHardware:
        config = HardwareConfig.model_validate(tomllib.loads(args.hardware_config.read_text(encoding="utf-8")))
        if config.kinematics is not None:
            urdf = args.hardware_config.parent / config.kinematics.urdf.expanduser()
            config = config.model_copy(update={"kinematics": config.kinematics.model_copy(update={"urdf": urdf})})
        transport = RosProcess(args.ros_python, config, motion=args.enable_motion, camera_topics={})
        camera_transport = RosProcess(args.ros_python, config, motion=False, cameras_only=True)
        try:
            return R1LiteHardware(
                transport,
                config,
                episode_id=args.run_id,
                task=args.task,
                instruction=args.instruction,
                camera_transport=camera_transport,
                allow_motion=args.enable_motion,
            )
        except BaseException:
            try:
                camera_transport.close()
            finally:
                transport.close()
            raise

    run_episode_server(
        description=__doc__ or "Serve one R1 Lite hardware episode.",
        integration=HARDWARE.integration,
        default_port=18790,
        default_task="tabletop_manipulation",
        default_instruction="Observe the R1 Lite.",
        build_adapter=_build,
        add_arguments=_add_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
