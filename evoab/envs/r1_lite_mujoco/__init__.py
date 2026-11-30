"""Client registration for a prepared R1 Lite MuJoCo episode."""

BENCHMARK_NAME = "r1_lite_mujoco"


def build_r1_lite_spec(name, tool_modules):
    from evoab.envs.prepared_episode import PreparedEpisodeSession
    from evoab.envs.simulation import build_simulation_spec

    def validate_episode(session):
        info = session.episode.description
        if info.integration != name or info.environment.metadata.get("physical_hardware"):
            raise ValueError(f"The URL must serve a {name} episode")

    def create_session(context):
        return PreparedEpisodeSession(context, validate_episode=validate_episode)

    spec = build_simulation_spec(name)
    spec.create_session = create_session
    spec.tool_modules = tool_modules
    return spec


def get_integration_spec():
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES

    return build_r1_lite_spec(BENCHMARK_NAME, DIRECT_IK_TOOL_MODULES)
