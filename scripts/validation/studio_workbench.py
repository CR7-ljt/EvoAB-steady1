"""Offline checks for Studio v2 custom instructions, sampled trace frames and static assets."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from evoab.apps.workbench import cli as wb_cli
from evoab.apps.workbench import direct_trace, launcher, runs, service, trace


class StudioWorkbenchTests(unittest.TestCase):
    def test_managed_benchmark_custom_instruction_validation_and_command(self):
        task = {
            "task": "libero_spatial/pick_bowl",
            "suite": "libero_spatial",
            "embodiment": "Panda",
            "instruction": "Pick up the black bowl and place it on the plate",
            "max_steps": 220,
        }
        fake_method = {
            "id": "tools",
            "label": "Tools",
            "agent": "native",
            "fixed_effort": None,
            "act": ["tools"],
            "roles": ["main"],
            "stateless": False,
            "agents": [{"id": "native"}],
        }
        fake_agent = SimpleNamespace(
            cli_flags=(),
            options=(),
            validate_preset=None,
            probe_preset=None,
        )

        req_custom = launcher.LaunchRequest(
            integration="libero",
            profile="default",
            task=task["task"],
            model="demo-preset",
            instruction="  Move the black bowl 8 cm right of the plate  ",
        )
        with (
            patch.object(launcher, "methods", return_value=(fake_method,)),
            patch.object(launcher, "agent_launch", return_value=fake_agent),
            patch.object(launcher.benchmarks, "launch_target", return_value=("libero_spatial", "pick_bowl")),
            patch.object(launcher.benchmarks, "task_info", return_value=task),
            patch.object(launcher, "resolve_run_recipe", return_value=SimpleNamespace(entry=SimpleNamespace(brain=SimpleNamespace(model_preset=None)), roles={})),
            patch("evoab.agent.models.catalog.presets", return_value=[{"name": "demo-preset"}]),
        ):
            resolved = launcher.validate(req_custom)
            self.assertEqual(resolved["task"], task["task"])

            # Still reject external episode fields on managed benchmarks.
            with self.assertRaisesRegex(ValueError, "managed Docker containers"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", env_url="http://127.0.0.1:9999",
                ))

            # Reject NUL byte or overly long instruction.
            with self.assertRaisesRegex(ValueError, "8192"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", instruction="bad\x00instruction",
                ))

            # Verify launch() passes --instruction for custom instructions and omits it for default.
            captured = []
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                with patch.object(launcher.jobs, "start", side_effect=lambda cmd, rec, **kw: captured.append((cmd, kw)) or 1):
                    launcher.launch(req_custom, task, root)
                    req_default = launcher.LaunchRequest(
                        integration="libero", profile="default", task=task["task"],
                        model="demo-preset", instruction=task["instruction"],
                    )
                    launcher.launch(req_default, task, root)

            cmd_custom, meta_custom = captured[0]
            self.assertIn("--instruction", cmd_custom)
            self.assertEqual(cmd_custom[cmd_custom.index("--instruction") + 1], "Move the black bowl 8 cm right of the plate")
            self.assertTrue(meta_custom["custom_instruction"])
            self.assertEqual(meta_custom["default_instruction"], task["instruction"])
            self.assertEqual(meta_custom["instruction"], "Move the black bowl 8 cm right of the plate")

            cmd_default, meta_default = captured[1]
            self.assertNotIn("--instruction", cmd_default)
            self.assertFalse(meta_default["custom_instruction"])

    def test_workbench_cli_launch_accepts_instruction(self):
        parser = wb_cli.build_parser()
        args = parser.parse_args([
            "runs", "launch",
            "--benchmark", "libero",
            "--task", "libero_spatial/pick_bowl",
            "--instruction", "Place the bowl on the right side",
        ])
        self.assertEqual(args.instruction, "Place the bowl on the right side")

    def test_custom_instruction_benchmark_run_summarizes_as_unverified(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "libero_1796000000_abcd1234"
            run_dir.mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "suite": "libero_spatial",
                "instruction": "Move the black bowl right of the plate",
                "task_success": None,
                "accepted": True,
                "elapsed_s": 28.4,
                "steps": 16,
                "episode_identity": {
                    "task": "Pick up the black bowl and place it on the plate",
                    "metadata": {"instruction": "Pick up the black bowl and place it on the plate"},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(json.dumps({
                "type": "native_outcome",
                "outcome": {"task_success": None, "scene_outcome": {"task_success": False}, "native_steps": 16},
            }) + "\n", encoding="utf-8")

            summary = runs.summarize_run(run_dir)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["status"], "unverified")
            self.assertTrue(summary["custom_instruction"])
            self.assertEqual(summary["default_instruction"], "Pick up the black bowl and place it on the plate")
            self.assertEqual(summary["instruction"], "Move the black bowl right of the plate")

    def test_sampled_images_and_telemetry_in_direct_and_agent_traces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # 1) Direct run with stride-sampled images (direct/frames.jsonl has empty images).
            d_run = root / "libero_pro_1796000001_11112222"
            (d_run / "direct").mkdir(parents=True)
            (d_run / "environment" / "images").mkdir(parents=True)
            img_a = d_run / "environment" / "images" / "agentview_0.png"
            img_w = d_run / "environment" / "images" / "wrist_0.png"
            Image.new("RGB", (32, 32), (20, 40, 60)).save(img_a)
            Image.new("RGB", (32, 32), (60, 40, 20)).save(img_w)
            (d_run / "direct" / "policy.json").write_text(json.dumps({
                "instruction": "Custom direct task",
                "control_hz": 20.0,
                "max_episode_steps": 220,
                "cameras": ["agentview", "wrist"],
            }), encoding="utf-8")
            (d_run / "deployment.json").write_text(json.dumps({
                "image": "evoab/libero-pro:env-abc123",
                "runtime": "libero_pro",
            }), encoding="utf-8")
            (d_run / "direct" / "frames.jsonl").write_text(
                json.dumps({"step": 0, "captured_at": 100.0, "proprio": {"ee_pos": [0.1, 0.2, 0.3], "gripper_closure": 0.0}, "images": {}}) + "\n"
                + json.dumps({"step": 1, "captured_at": 100.05, "proprio": {"ee_pos": [0.11, 0.2, 0.3], "gripper_closure": 0.1}, "images": {}}) + "\n",
                encoding="utf-8",
            )
            (d_run / "trajectory.jsonl").write_text(json.dumps({
                "type": "observation_sampled",
                "native_step": 0,
                "captured_at": 100.0,
                "snapshot_ref": str(d_run / "environment" / "artifacts" / "snap_0.json"),
                "image_paths": {
                    # Real managed runs record absolute paths in observation_sampled; trace must normalize them.
                    "agentview": str(img_a),
                    "wrist": "environment/images/wrist_0.png",
                },
            }) + "\n", encoding="utf-8")

            d_trace = direct_trace.build(d_run)
            self.assertEqual(d_trace["frames"][0]["images"]["agentview"], "environment/images/agentview_0.png")
            self.assertEqual(d_trace["frames"][1]["images"], {})
            self.assertEqual(d_trace["deployment"]["image"], "evoab/libero-pro:env-abc123")
            self.assertIn("reasoning_tokens", d_trace["totals"])
            self.assertIn("cached_input_tokens", d_trace["totals"])
            self.assertEqual(trace.run_file(d_run, "environment/images/agentview_0.png"), img_a)
            with self.assertRaises(PermissionError):
                trace.run_file(d_run, "../secret.png")

            # 2) Agent run with sampled frames & snapshot proprioception (no monitor_frames.jsonl).
            a_run = root / "libero_1796000002_33334444"
            (a_run / "environment" / "images").mkdir(parents=True)
            (a_run / "environment" / "artifacts").mkdir(parents=True)
            a_img = a_run / "environment" / "images" / "cam_0.png"
            Image.new("RGB", (32, 32), (10, 90, 20)).save(a_img)
            (a_run / "environment" / "artifacts" / "snap_0.json").write_text(json.dumps({
                "state": {"arms": {"default": {"control_pose": {"position": [0.2, -0.1, 0.85]}, "gripper": 0.9}}},
            }), encoding="utf-8")
            (a_run / "result.json").write_text(json.dumps({
                "instruction": "Custom agent task",
                "episode_identity": {
                    "task": "Default agent task",
                    "environment": {"control_frequency_hz": 20.0},
                },
            }), encoding="utf-8")
            (a_run / "monitor.json").write_text(json.dumps({
                "started_at": 200.0,
                "instruction": "Stale monitor instruction",
                "default_instruction": "Default agent task",
            }), encoding="utf-8")
            (a_run / "trajectory.jsonl").write_text(json.dumps({
                "type": "observation_sampled",
                "native_step": 0,
                "captured_at": 201.0,
                "snapshot_ref": "environment/artifacts/snap_0.json",
                "image_paths": {"agentview": "environment/images/cam_0.png"},
            }) + "\n", encoding="utf-8")

            a_trace = trace.build_trace(a_run)
            self.assertEqual(a_trace["instruction"], "Custom agent task")
            self.assertEqual(a_trace["default_instruction"], "Default agent task")
            self.assertEqual(a_trace["control_hz"], 20.0)
            self.assertEqual(len(a_trace["frames"]), 1)
            self.assertEqual(a_trace["frames"][0]["cameras"]["agentview"], "environment/images/cam_0.png")
            self.assertEqual(a_trace["frames"][0]["arms"]["default"]["position"], [0.2, -0.1, 0.85])

    def test_workbench_runs_memoizes_and_tolerates_catalog_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in ("11111111", "22222222"):
                run_dir = root / f"libero_179600000{idx[0]}_{idx}"
                run_dir.mkdir(parents=True)
                (run_dir / "config.json").write_text(json.dumps({
                    "integration": "libero",
                    "runtime_profile": "default",
                }), encoding="utf-8")
                (run_dir / "result.json").write_text(json.dumps({
                    "integration": "libero",
                    "task_id": "libero_spatial/pick_bowl",
                    "task_success": True,
                }), encoding="utf-8")

            # Run that already has both instruction and default_instruction should skip catalog lookup.
            complete_dir = root / "libero_1796000003_33333333"
            complete_dir.mkdir(parents=True)
            (complete_dir / "config.json").write_text(json.dumps({
                "integration": "libero",
                "runtime_profile": "default",
            }), encoding="utf-8")
            (complete_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/other_task",
                "instruction": "Custom task",
                "task_success": None,
                "episode_identity": {"task": "Default task"},
            }), encoding="utf-8")

            wb = service.Workbench(root)
            calls: list[tuple[str, str, str]] = []

            def fake_task_info(integration: str, profile: str, task: str):
                calls.append((integration, profile, task))
                return {"instruction": "Pick up the bowl"}

            with patch.object(service.benchmarks, "task_info", side_effect=fake_task_info):
                listed = wb.runs()
            self.assertEqual(calls, [("libero", "default", "libero_spatial/pick_bowl")])
            by_short = {r["short_id"]: r for r in listed}
            self.assertEqual(by_short["11111111"]["instruction"], "Pick up the bowl")
            self.assertEqual(by_short["22222222"]["default_instruction"], "Pick up the bowl")

            with patch.object(service.benchmarks, "task_info", side_effect=RuntimeError("catalog offline")):
                degraded = wb.runs()
            self.assertEqual(len(degraded), 3)

    def test_studio_serves_v2_shell_and_static_assets(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app

        with TemporaryDirectory() as tmp:
            app = create_app(Path(tmp))
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                for asset in ("studio.css", "steps.js", "stage.js", "app.js"):
                    self.assertIn(f"/static/{asset}?v=", home.text)
                    res = client.get(f"/static/{asset}")
                    self.assertEqual(res.status_code, 200, asset)
                self.assertEqual(client.get("/static/layout.css").status_code, 200)


if __name__ == "__main__":
    unittest.main()
