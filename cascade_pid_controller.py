#!/usr/bin/env python3
"""Cascade PID controller skeleton for KUKA KR300 MuJoCo model.

Outer loop: position PID at 0.8 ms
Inner loop: velocity PID at 0.2 ms

This matches the benchmark description timing hierarchy (Appendix A/C),
while keeping the control law explicit and easy to tune.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

try:
    from mujoco import viewer
except Exception:  # pragma: no cover
    viewer = None


JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


@dataclass
class PIDState:
    integ: np.ndarray
    prev_err: np.ndarray


def get_joint_state_maps(model: mujoco.MjModel):
    qadr = []
    vadr = []
    for name in JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint not found: {name}")
        qadr.append(model.jnt_qposadr[jid])
        vadr.append(model.jnt_dofadr[jid])
    return np.array(qadr, dtype=int), np.array(vadr, dtype=int)


def step_pid(err: np.ndarray, state: PIDState, dt: float, kp, ki, kd, i_limit):
    state.integ += err * dt
    state.integ = np.clip(state.integ, -i_limit, i_limit)
    derr = (err - state.prev_err) / dt
    state.prev_err = err.copy()
    return kp * err + ki * state.integ + kd * derr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--xml",
        default="/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_good.xml",
    )
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    qadr, vadr = get_joint_state_maps(model)
    dt = model.opt.timestep
    if abs(dt - 2e-4) > 1e-9:
        raise ValueError(f"Expected timestep 0.0002s for cascade schedule, got {dt}")

    # Timing from benchmark hierarchy: inner 0.2ms, outer 0.8ms.
    inner_dt = 2e-4
    outer_dt = 8e-4
    outer_stride = int(round(outer_dt / inner_dt))

    # Conservative initial gains; tune with dataset fitting in next step.
    kp_pos = np.array([20.0, 20.0, 18.0, 10.0, 10.0, 8.0])
    ki_pos = np.array([0.8, 0.8, 0.6, 0.4, 0.4, 0.2])
    kd_pos = np.array([0.2, 0.2, 0.2, 0.1, 0.1, 0.08])

    kp_vel = np.array([120.0, 120.0, 100.0, 55.0, 45.0, 40.0])
    ki_vel = np.array([20.0, 20.0, 15.0, 8.0, 6.0, 5.0])
    kd_vel = np.array([0.4, 0.4, 0.3, 0.15, 0.1, 0.08])

    vel_limit = np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0])  # rad/s command saturation
    tau_limit = np.array([1500.0, 1500.0, 1500.0, 500.0, 500.0, 500.0])  # Nm

    pos_pid = PIDState(np.zeros(6), np.zeros(6))
    vel_pid = PIDState(np.zeros(6), np.zeros(6))
    i_pos_limit = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3])
    i_vel_limit = np.array([20.0, 20.0, 20.0, 10.0, 8.0, 8.0])

    q_home = data.qpos[qadr].copy()
    qd_ref = np.zeros(6)

    # Small test trajectory around current posture.
    amp = np.array([0.08, 0.08, 0.06, 0.12, 0.12, 0.18])  # rad
    freq = np.array([0.07, 0.09, 0.08, 0.10, 0.11, 0.12])  # Hz

    def reference(t):
        phase = 2.0 * np.pi * freq * t
        return q_home + amp * np.sin(phase), amp * (2.0 * np.pi * freq) * np.cos(phase)

    if args.viewer and viewer is None:
        raise RuntimeError("mujoco.viewer not available in this environment")

    def run_loop(vw=None):
        n_steps = int(args.duration / dt)
        for k in range(n_steps):
            t = data.time
            q = data.qpos[qadr].copy()
            qd = data.qvel[vadr].copy()
            q_ref, qd_ff = reference(t)

            if k % outer_stride == 0:
                e_pos = q_ref - q
                qd_ref_pid = step_pid(
                    e_pos, pos_pid, outer_dt, kp_pos, ki_pos, kd_pos, i_pos_limit
                )
                qd_ref[:] = np.clip(qd_ff + qd_ref_pid, -vel_limit, vel_limit)

            e_vel = qd_ref - qd
            tau = step_pid(
                e_vel, vel_pid, inner_dt, kp_vel, ki_vel, kd_vel, i_vel_limit
            )
            tau = np.clip(tau, -tau_limit, tau_limit)
            data.ctrl[:6] = tau

            mujoco.mj_step(model, data)
            if vw is not None:
                vw.sync()

    if args.viewer:
        with viewer.launch_passive(model, data) as vw:
            run_loop(vw)
    else:
        run_loop(None)
        q_end = data.qpos[qadr]
        print("DONE time=", data.time)
        print("q_end(rad)=", np.array2string(q_end, precision=4))


if __name__ == "__main__":
    main()

