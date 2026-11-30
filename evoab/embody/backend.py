"""A selectable robot backend and its episode service identity."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RobotBackend:
    robot: str
    backend: str
    integration: str
    module: str
    physical: bool

    def check_identity(self, info) -> None:
        metadata = info.environment.metadata
        if info.integration != self.integration or metadata.get("physical_hardware") is not self.physical:
            raise ValueError(f"Expected {self.robot}/{self.backend}, received {info.integration} "
                             f"with physical_hardware={metadata.get('physical_hardware')!r}")
