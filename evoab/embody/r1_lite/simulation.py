"""R1 Lite MuJoCo client integration."""

from evoab.embody.r1_lite import MUJOCO


def get_integration_spec():
    from evoab.envs.gripper import gripper_module
    from evoab.envs.simulation import build_simulation_spec
    from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, NAMES

    spec = build_simulation_spec(MUJOCO.integration)
    spec.tool_modules = tuple(
        gripper_module((*NAMES, CHECK_MOVE_FEASIBILITY)) if module.name == "gripper" else module
        for module in spec.tool_modules
    )
    return spec
