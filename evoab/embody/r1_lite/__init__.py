"""Galaxea R1 Lite and its prepared episode backends."""

from evoab.embody.backend import RobotBackend

HARDWARE = RobotBackend("r1_lite", "hardware", "r1_lite", __name__, True)
MUJOCO = RobotBackend("r1_lite", "mujoco", "r1_lite_mujoco", __name__ + ".simulation", False)
BACKENDS = (MUJOCO, HARDWARE)


def get_integration_spec():
    from evoab.embody.runtime.registration import build_hardware_integration_spec

    return build_hardware_integration_spec(HARDWARE)
