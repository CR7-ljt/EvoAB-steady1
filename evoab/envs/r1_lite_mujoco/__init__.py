"""Client registration for a prepared R1 Lite MuJoCo episode."""

BENCHMARK_NAME = "r1_lite_mujoco"


def _validate_episode(session):
    info = session.episode.description
    if info.integration != BENCHMARK_NAME or info.environment.metadata.get("physical_hardware"):
        raise ValueError("The URL must serve an R1 Lite MuJoCo episode")


def _create_session(context):
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    return PreparedEpisodeSession(context, validate_episode=_validate_episode)


def get_integration_spec():
    from evoab.envs.gripper import gripper_module
    from evoab.envs.simulation import build_simulation_spec
    from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, NAMES

    spec = build_simulation_spec(BENCHMARK_NAME)
    spec.create_session = _create_session
    spec.tool_modules = tuple(
        gripper_module((*NAMES, CHECK_MOVE_FEASIBILITY)) if module.name == "gripper" else module
        for module in spec.tool_modules
    )
    return spec
