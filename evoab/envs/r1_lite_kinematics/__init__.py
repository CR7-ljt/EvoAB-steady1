"""Client registration for the robot-only R1 Lite kinematics benchmark."""

BENCHMARK_NAME = "r1_lite_kinematics"
TASK = "kinematics_check"


def get_integration_spec():
    from evoab.envs.episode_tools import EPISODE_MODULE, SCENE_MODULE, SKILLS_MODULE
    from evoab.envs.gripper import gripper_module
    from evoab.envs.r1_lite_mujoco import build_r1_lite_spec
    from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY

    modules = (SKILLS_MODULE, SCENE_MODULE, gripper_module((CHECK_MOVE_FEASIBILITY,)), EPISODE_MODULE)
    return build_r1_lite_spec(BENCHMARK_NAME, modules)
