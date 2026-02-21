#!/usr/bin/env python3
"""Launch MuJoCo viewer and visualize COM + inertia for each link."""

from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def _read_custom_vector(root: ET.Element, name: str) -> np.ndarray | None:
    custom = root.find("custom")
    if custom is None:
        return None
    for n in custom.findall("numeric"):
        if n.get("name") == name:
            data = (n.get("data") or "").strip()
            if not data:
                return None
            vals = np.fromstring(data, sep=" ", dtype=float)
            return vals
    return None


def _read_custom_scalar(root: ET.Element, name: str) -> float | None:
    v = _read_custom_vector(root, name)
    if v is None or v.size != 1:
        return None
    return float(v[0])


def _load_stribeck_params(xml_path: Path) -> dict[str, np.ndarray] | None:
    root = ET.parse(xml_path).getroot()
    tau_c = _read_custom_vector(root, "fric_tau_c")
    tau_static = _read_custom_vector(root, "fric_tau_static")
    v_stribeck = _read_custom_vector(root, "fric_v_stribeck")
    sign_smooth = _read_custom_vector(root, "fric_sign_smooth")
    if tau_c is None or tau_static is None or v_stribeck is None or sign_smooth is None:
        return None
    if not (tau_c.shape == tau_static.shape == v_stribeck.shape == sign_smooth.shape == (6,)):
        return None
    return {
        "tau_c": tau_c,
        "tau_static": tau_static,
        "v_stribeck": v_stribeck,
        "sign_smooth": sign_smooth,
    }


def _load_hwc_params(xml_path: Path) -> dict[str, float] | None:
    root = ET.parse(xml_path).getroot()
    alpha = _read_custom_scalar(root, "hwc_alpha_equiv")
    beta = _read_custom_scalar(root, "hwc_beta_equiv")
    q2_offset = _read_custom_scalar(root, "hwc_q2_offset_rad")
    D = _read_custom_scalar(root, "hwc_geom_D_m")
    k = _read_custom_scalar(root, "hwc_geom_k_m")
    if alpha is None or beta is None or q2_offset is None or D is None or k is None:
        return None
    if not (D > k > 0.0 and alpha > 0.0 and beta >= 0.0):
        return None
    return {
        "alpha": alpha,
        "beta": beta,
        "q2_offset": q2_offset,
        "D": D,
        "k": k,
    }


def _stribeck_increment(v: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
    """Return Stribeck increment only, excluding Coulomb/viscous parts (Nm)."""
    ratio = np.abs(v) / p["v_stribeck"]
    shape = np.exp(-(ratio**2))
    sign_soft = np.tanh(p["sign_smooth"] * v)
    return (p["tau_static"] - p["tau_c"]) * shape * sign_soft


def _hwc_torque_j2(q2: float, p: dict[str, float]) -> float:
    q2e = float(q2 + p["q2_offset"])
    D = p["D"]
    k = p["k"]
    l = D - k
    dl = np.sqrt(D * D + k * k - 2.0 * D * k * np.cos(q2e)) - l
    h = (D * k * np.sin(q2e)) / (l + dl)
    denom = max(1.0 - p["beta"] * dl, 1e-6)
    return float(h * p["alpha"] / denom)


def _apply_external_torques(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fric: dict[str, np.ndarray] | None,
    hwc: dict[str, float] | None,
    joint_dofs: list[int],
    joint2_dof: int | None,
    joint2_qpos: int | None,
) -> None:
    data.qfrc_applied[:] = 0.0
    if fric is not None:
        dofs = np.asarray(joint_dofs, dtype=int)
        v = data.qvel[dofs]
        tau_inc = _stribeck_increment(v, fric)
        data.qfrc_applied[dofs] = tau_inc
    if hwc is not None and joint2_dof is not None and joint2_qpos is not None:
        q2 = float(data.qpos[joint2_qpos])
        data.qfrc_applied[joint2_dof] += _hwc_torque_j2(q2, hwc)


def main() -> None:
    parser = argparse.ArgumentParser(description="View identified MJCF with COM/inertia visualization.")
    parser.add_argument(
        "--xml",
        default="kr300_r2500_ultra_identified.xml",
        help="MJCF path to visualize",
    )
    parser.add_argument(
        "--realtime",
        dest="realtime",
        action="store_true",
        default=True,
        help="Wall-clock synchronized simulation (default: enabled).",
    )
    parser.add_argument(
        "--no-realtime",
        dest="realtime",
        action="store_false",
        help="Disable realtime stepping (paused static pose visualization).",
    )
    parser.add_argument(
        "--stribeck-external",
        dest="stribeck_external",
        action="store_true",
        default=True,
        help="Inject Stribeck increment externally via qfrc_applied for joint1..joint6 (default: enabled).",
    )
    parser.add_argument(
        "--no-stribeck-external",
        dest="stribeck_external",
        action="store_false",
        help="Disable external Stribeck increment.",
    )
    parser.add_argument(
        "--hwc-external",
        dest="hwc_external",
        action="store_true",
        default=True,
        help="Inject equivalent HWC torque externally via qfrc_applied on joint2 (default: enabled).",
    )
    parser.add_argument(
        "--no-hwc-external",
        dest="hwc_external",
        action="store_false",
        help="Disable external HWC torque.",
    )
    args = parser.parse_args()

    xml_path = Path(args.xml)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    link_names = ["link1", "link2", "link3", "link4", "link5", "link6"]
    link_ids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)) for n in link_names]
    link_colors = np.array(
        [
            [1.0, 0.1, 0.1, 0.9],
            [0.1, 1.0, 0.1, 0.9],
            [0.1, 0.6, 1.0, 0.9],
            [1.0, 0.8, 0.1, 0.9],
            [0.9, 0.2, 1.0, 0.9],
            [0.1, 1.0, 1.0, 0.9],
        ],
        dtype=float,
    )
    fric = _load_stribeck_params(xml_path) if args.stribeck_external else None
    hwc = _load_hwc_params(xml_path) if args.hwc_external else None
    joint_dofs: list[int] = []
    joint2_dof: int | None = None
    joint2_qpos: int | None = None
    if fric is not None:
        for jn in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
            if jid < 0:
                raise RuntimeError(f"Joint not found: {jn}")
            joint_dofs.append(int(model.jnt_dofadr[jid]))
        print("[viewer] external Stribeck increment is enabled.")
    elif args.stribeck_external:
        print("[viewer] external Stribeck requested but fric_* params missing/invalid in <custom>; skipped.")
    if hwc is not None:
        jid2 = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint2"))
        if jid2 < 0:
            raise RuntimeError("Joint not found: joint2")
        joint2_dof = int(model.jnt_dofadr[jid2])
        joint2_qpos = int(model.jnt_qposadr[jid2])
        print("[viewer] external HWC torque is enabled (joint2).")
    elif args.hwc_external:
        print("[viewer] external HWC requested but hwc_* params missing/invalid in <custom>; skipped.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
        # viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.sync()
        print("[viewer] COM/inertia visualization enabled (press ESC to close window).")
        wall_t0 = time.perf_counter()
        sim_t0 = float(data.time)
        while viewer.is_running():
            if args.realtime:
                # Advance simulation time to track wall-clock time, independent of render FPS.
                target_sim_time = sim_t0 + (time.perf_counter() - wall_t0)
                steps = 0
                while float(data.time) + 0.5 * model.opt.timestep < target_sim_time:
                    _apply_external_torques(model, data, fric, hwc, joint_dofs, joint2_dof, joint2_qpos)
                    mujoco.mj_step(model, data)
                    steps += 1
                    if steps >= 10000:
                        break
                if steps == 0:
                    time.sleep(0.0005)
            else:
                _apply_external_torques(model, data, fric, hwc, joint_dofs, joint2_dof, joint2_qpos)
                mujoco.mj_forward(model, data)
            # Draw per-link COM markers (xipos is per-body COM in world frame).
            viewer.user_scn.ngeom = 0
            for i, bid in enumerate(link_ids):
                pos = data.xipos[bid].copy()
                g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.03, 0.0, 0.0], dtype=float),
                    pos,
                    np.eye(3, dtype=float).reshape(-1),
                    link_colors[i],
                )
                viewer.user_scn.ngeom += 1
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
