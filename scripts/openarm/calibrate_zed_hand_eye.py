"""SSH-friendly ZED-M hand-eye calibration (collect + Kabsch SVD solve) for EvoAB-v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyzed.sl as sl

from evoab.embody.openarm.dora_driver import OpenArmDoraDriver
from evoab.embody.openarm.hardware_server import load_hardware_config
from evoab.embody.openarm.kinematics import OpenArmDualKinematics


def _draw_grid(bgr: np.ndarray, step: int = 100) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (0, 255, 0), 1)
        cv2.putText(img, str(x), (x + 3, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (0, 255, 0), 1)
        cv2.putText(img, str(y), (4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def cmd_collect(args: argparse.Namespace) -> None:
    cfg = load_hardware_config(args.hardware_config)
    zed_cfg = next((c for c in cfg.cameras if c.backend == "zed"), None)
    if zed_cfg is None:
        raise RuntimeError("No ZED camera found in hardware config")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("sample_*_meta.json"))
    idx = len(existing)

    driver = OpenArmDoraDriver(cfg.arms)
    kin = OpenArmDualKinematics(cfg.arms.sides)
    zed = sl.Camera()
    try:
        params = sl.InitParameters()
        params.camera_fps = zed_cfg.fps
        params.coordinate_units = sl.UNIT.METER
        params.depth_mode = sl.DEPTH_MODE.ULTRA
        if zed_cfg.serial_number is not None:
            params.set_from_serial_number(zed_cfg.serial_number)
        status = zed.open(params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open ZED: {status}")

        image_mat, depth_mat = sl.Mat(), sl.Mat()
        runtime = sl.RuntimeParameters()
        for _ in range(5):
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError("ZED grab failed")
        zed.retrieve_image(image_mat, sl.VIEW.LEFT)
        zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
        bgr = np.ascontiguousarray(image_mat.get_data()[:, :, :3])
        depth = np.array(depth_mat.get_data(), dtype=np.float32, copy=True)
        depth[~np.isfinite(depth) | (depth <= 0.0) | (depth > 20.0)] = np.nan

        calib = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        K = [[float(calib.fx), 0.0, float(calib.cx)], [0.0, float(calib.fy), float(calib.cy)], [0.0, 0.0, 1.0]]

        sample = driver.read_state(fresh=True)
        poses = kin.fk({s: list(a.joints) for s, a in sample.arms.items()})
        arm_pos = {s: [float(v) for v in p.position] for s, p in poses.items()}
    finally:
        zed.close()
        driver.close()

    stem = f"sample_{idx:02d}"
    cv2.imwrite(str(out_dir / f"{stem}_rgb.png"), bgr)
    cv2.imwrite(str(out_dir / f"{stem}_grid.png"), _draw_grid(bgr))
    np.save(out_dir / f"{stem}_depth.npy", depth)
    meta = {"sample": stem, "image_size": [int(bgr.shape[1]), int(bgr.shape[0])], "K": K, "arm_positions": arm_pos}
    (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / stem}_*  |  K fx={K[0][0]:.2f}, fy={K[1][1]:.2f}, cx={K[0][2]:.2f}, cy={K[1][2]:.2f}")
    print(f"Arm FK positions (arm_origin): {arm_pos}")


def cmd_solve(args: argparse.Namespace) -> None:
    # Each --point has format: sample_00:left:620,410
    p_opt_list, p_arm_list, labels = [], [], []
    for item in args.point:
        stem, side, uv_str = item.split(":")
        u, v = (int(round(float(x))) for x in uv_str.split(","))
        meta = json.loads((args.out_dir / f"{stem}_meta.json").read_text(encoding="utf-8"))
        depth = np.load(args.out_dir / f"{stem}_depth.npy")
        r = args.patch_radius
        patch = depth[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
        valid = patch[np.isfinite(patch)]
        if valid.size == 0:
            raise RuntimeError(f"{item}: no valid depth around ({u}, {v})")
        z = float(np.median(valid))
        K = np.array(meta["K"], dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        p_opt = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)
        p_arm = np.array(meta["arm_positions"][side], dtype=np.float64)
        p_opt_list.append(p_opt)
        p_arm_list.append(p_arm)
        labels.append(f"{stem}:{side} (u={u},v={v},z={z:.3f}m)")

    P = np.vstack(p_opt_list)  # Nx3 optical
    Q = np.vstack(p_arm_list)  # Nx3 arm_origin
    if len(P) < 3:
        raise RuntimeError("Need at least 3 non-collinear points to solve rigid transform")

    p_mean, q_mean = P.mean(axis=0), Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean

    pred = (R @ P.T).T + t
    errs_mm = np.linalg.norm(pred - Q, axis=1) * 1000.0
    rmse_mm = float(np.sqrt(np.mean(errs_mm ** 2)))
    print(f"Solved with {len(P)} correspondences | RMSE = {rmse_mm:.1f} mm")
    for lbl, err in zip(labels, errs_mm):
        print(f"  {lbl}: error = {err:.1f} mm")

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    print("\n# Paste into [[cameras]] (name = \"scene\") in hardware_v2.local.toml:")
    print("extrinsic_arm_from_optical = [")
    for row in T:
        print("  [" + ", ".join(f"{v:.6f}" for v in row) + "],")
    print("]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_col = sub.add_parser("collect")
    p_col.add_argument("--hardware-config", type=Path, required=True)
    p_col.add_argument("--out-dir", type=Path, default=Path("/tmp/zed_hand_eye"))
    p_sol = sub.add_parser("solve")
    p_sol.add_argument("--out-dir", type=Path, default=Path("/tmp/zed_hand_eye"))
    p_sol.add_argument("--patch-radius", type=int, default=4)
    p_sol.add_argument("--point", action="append", required=True, help="sample_00:left:u,v")
    args = parser.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    else:
        cmd_solve(args)


if __name__ == "__main__":
    main()
