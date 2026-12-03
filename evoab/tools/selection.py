"""Named tool groups shared by recipes and launchers."""

TOOL_GROUPS = {
    "@scene": ("view_env_state", "capture_scene", "locate"),
    "@motion": ("move",),
    "@observation": ("capture_observation", "get_latest_observation", "get_observation",
                     "list_observations", "publish_insight", "get_latest_insight", "read_insight_updates"),
}
