#!/usr/bin/env python3
"""Plot real-vs-model curves for KR300.

Conventions:
- State q/qdot/qddot are joint-side (rad, rad/s, rad/s^2).
- Torque tau_meas is motor-side from dataset, unit Nm.
- Forward replay uses MJCF actuator controls (tau commands) and compares state trajectories.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_preprocess import load_preprocess_config, preprocess_signals


JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
ACTUATOR_NAMES = ("tau_joint1", "tau_joint2", "tau_joint3", "tau_joint4", "tau_joint5", "tau_joint6")


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _to_qddot(qdot: np.ndarray, time: np.ndarray) -> np.ndarray:
    if time.size < 2:
        return np.zeros_like(qdot)
    dt = float(np.median(np.diff(time)))
    return np.gradient(qdot, dt, axis=1)


def _simulate_forward_with_tau(
    xml_path: Path,
    time_s: np.ndarray,
    q0: np.ndarray,
    qdot0: np.ndarray,
    tau_motor_cmd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    qadr = []
    vadr = []
    for jn in JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise ValueError(f"Joint not found in xml: {jn}")
        qadr.append(int(model.jnt_qposadr[jid]))
        vadr.append(int(model.jnt_dofadr[jid]))
    qadr = np.asarray(qadr, dtype=int)
    vadr = np.asarray(vadr, dtype=int)

    aidx = []
    for an in ACTUATOR_NAMES:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        if aid < 0:
            raise ValueError(f"Actuator not found in xml: {an}")
        aidx.append(int(aid))
    aidx = np.asarray(aidx, dtype=int)

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[qadr] = q0
    data.qvel[vadr] = qdot0
    mujoco.mj_forward(model, data)

    T = time_s.size
    q_sim = np.zeros((6, T), dtype=float)
    qdot_sim = np.zeros((6, T), dtype=float)
    q_sim[:, 0] = data.qpos[qadr]
    qdot_sim[:, 0] = data.qvel[vadr]

    dt_m = float(model.opt.timestep)
    for k in range(T - 1):
        dt = max(float(time_s[k + 1] - time_s[k]), dt_m)
        nsub = max(1, int(np.round(dt / dt_m)))
        data.ctrl[aidx] = tau_motor_cmd[:, k]
        for _ in range(nsub):
            mujoco.mj_step(model, data)
        q_sim[:, k + 1] = data.qpos[qadr]
        qdot_sim[:, k + 1] = data.qvel[vadr]
    return q_sim, qdot_sim


def _plot_6x(
    t: np.ndarray,
    y_real: np.ndarray,
    y_model: np.ndarray,
    y_model2: np.ndarray | None,
    ylabel: str,
    title: str,
    out_html: Path,
) -> None:
    fig = make_subplots(rows=2, cols=3, subplot_titles=[f"J{i}" for i in range(1, 7)])
    real_color = "#1f77b4"
    model_color = "#d62728"
    model2_color = "#2ca02c"
    for j in range(6):
        r, c = (j // 3) + 1, (j % 3) + 1
        fig.add_trace(
            go.Scatter(
                x=t,
                y=y_real[j],
                mode="lines",
                name="real",
                legendgroup="real",
                showlegend=(j == 0),
                line={"color": real_color, "width": 1.5},
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=y_model[j],
                mode="lines",
                name="physics+residual",
                legendgroup="model",
                showlegend=(j == 0),
                line={"color": model_color, "width": 1.5},
            ),
            row=r,
            col=c,
        )
        if y_model2 is not None:
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=y_model2[j],
                    mode="lines",
                    name="physics_only",
                    legendgroup="model2",
                    showlegend=(j == 0),
                    line={"color": model2_color, "width": 1.2},
                ),
                row=r,
                col=c,
            )
        fig.update_yaxes(title_text=ylabel, row=r, col=c)
        fig.update_xaxes(title_text="time (s)", row=r, col=c)
    fig.update_layout(title=title, template="plotly_white", height=800, width=1400)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot real-vs-model q/qd/qdd/tau curves.")
    parser.add_argument(
        "--recording",
        default="/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data/recording_2021_12_15_22H_58M.mat",
        help="Path to one recording_*.mat file.",
    )
    parser.add_argument(
        "--xml",
        default=str(ROOT / "kr300_r2500_ultra_identified.xml"),
        help="MJCF model path for forward replay.",
    )
    parser.add_argument(
        "--snapshot",
        default=str(ROOT / "params/identified_params_hwc_friction_focus_noobs.json"),
        help="Parameter snapshot path for inverse-dynamics torque prediction.",
    )
    parser.add_argument(
        "--preprocess-config",
        default=str(ROOT / "configs/preprocess_noobs.json"),
        help="Shared preprocess config path used before id/plot.",
    )
    parser.add_argument(
        "--outdir",
        default=str(ROOT / "reports/plots"),
        help="Output directory for generated figures.",
    )
    args = parser.parse_args()

    rec = Path(args.recording)
    xml = Path(args.xml)
    snapshot = Path(args.snapshot)
    preprocess_cfg_path = Path(args.preprocess_config)
    outdir = Path(args.outdir)

    m = sio.loadmat(str(rec))
    q_deg, qd_deg = _stack_joint_side_measurement(m)
    t = np.ravel(m["time"].astype(float))
    t = t - t[0]

    q_real_raw = np.deg2rad(q_deg)
    qdot_real_raw = np.deg2rad(qd_deg)
    tau_meas_raw = m["tau_meas"].astype(float)
    preprocess_cfg = load_preprocess_config(preprocess_cfg_path)
    q_real, qdot_real, qddot_real, tau_meas_motor, _ = preprocess_signals(
        q=q_real_raw,
        qdot=qdot_real_raw,
        tau_meas_motor=tau_meas_raw,
        time_s=t,
        cfg=preprocess_cfg,
    )

    q_sim, qdot_sim = _simulate_forward_with_tau(
        xml_path=xml,
        time_s=t,
        q0=q_real[:, 0],
        qdot0=qdot_real[:, 0],
        tau_motor_cmd=tau_meas_motor,
    )
    qddot_sim = _to_qddot(qdot_sim, t)

    idyn = KR300InverseDynamics(xml_path=xml, param_snapshot_path=snapshot)
    idyn_phys = KR300InverseDynamics(xml_path=xml, param_snapshot_path=snapshot, residual_enabled=False)
    tau_pred_motor = idyn.batch_compute(
        q_real.T,
        qdot_real.T,
        qddot_real.T,
        output_side="motor",
    )["tau_total_output"].T
    tau_pred_motor_phys = idyn_phys.batch_compute(
        q_real.T,
        qdot_real.T,
        qddot_real.T,
        output_side="motor",
    )["tau_total_output"].T

    stem = rec.stem
    _plot_6x(
        t,
        q_real,
        q_sim,
        None,
        "q (rad)",
        f"{stem}: Position Real vs Model (Forward Replay)",
        outdir / f"{stem}_q_compare.html",
    )
    _plot_6x(
        t,
        qdot_real,
        qdot_sim,
        None,
        "qdot (rad/s)",
        f"{stem}: Velocity Real vs Model (Forward Replay)",
        outdir / f"{stem}_qdot_compare.html",
    )
    _plot_6x(
        t,
        qddot_real,
        qddot_sim,
        None,
        "qddot (rad/s^2)",
        f"{stem}: Acceleration Real vs Model (Forward Replay)",
        outdir / f"{stem}_qddot_compare.html",
    )
    _plot_6x(
        t,
        tau_meas_motor,
        tau_pred_motor,
        tau_pred_motor_phys,
        "tau (Nm, motor-side)",
        f"{stem}: Torque Real vs Model (Inverse Dynamics, with/without residual)",
        outdir / f"{stem}_tau_compare.html",
    )

    print(f"[plot] recording: {rec}")
    print(f"[plot] xml: {xml}")
    print(f"[plot] snapshot: {snapshot}")
    print(f"[plot] preprocess config: {preprocess_cfg_path}")
    print(f"[plot] wrote: {outdir / (stem + '_q_compare.html')}")
    print(f"[plot] wrote: {outdir / (stem + '_qdot_compare.html')}")
    print(f"[plot] wrote: {outdir / (stem + '_qddot_compare.html')}")
    print(f"[plot] wrote: {outdir / (stem + '_tau_compare.html')}")


if __name__ == "__main__":
    main()
