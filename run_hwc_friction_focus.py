#!/usr/bin/env python3
"""Run focused identification: frozen inertials + HWC + friction."""

from __future__ import annotations

from pathlib import Path
import subprocess


def run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    py = ["conda", "run", "-n", "nerd_py310", "python"]

    # 1) Freeze baseline inertials and write identified xml from it.
    run(py + ["scripts/freeze_baseline_inertials.py"])
    run(
        py
        + [
            "scripts/write_identified_mjcf.py",
            "--base-xml",
            "kr300_r2500_ultra_baseline_id.xml",
            "--identified-json",
            "params/identified_inertial_frozen_baseline.json",
            "--out-xml",
            "kr300_r2500_ultra_identified.xml",
        ]
    )
    # Sanity check: base_link inertial must be explicitly present after freeze-write.
    run(
        py
        + [
            "-c",
            (
                "import mujoco; "
                "m=mujoco.MjModel.from_xml_path('kr300_r2500_ultra_identified.xml'); "
                "bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'base_link'); "
                "print('[CHECK] base_link mass=', float(m.body_mass[bid]))"
            ),
        ]
    )

    # 2) HWC stable identification and embed into xml custom params.
    run(py + ["-c", "from kr300_hwc_identification import run_fit; run_fit('configs/fit_hwc_tau_ff_stable.json')"])
    run(
        py
        + [
            "scripts/write_identified_mjcf.py",
            "--base-xml",
            "kr300_r2500_ultra_baseline_id.xml",
            "--identified-json",
            "params/identified_inertial_frozen_baseline.json",
            "--out-xml",
            "kr300_r2500_ultra_identified.xml",
        ]
    )

    # 3) Friction-focused parameter fit (no reflected inertia stage).
    run(py + ["-c", "from kr300_param_fit import run_fit; run_fit('configs/fit_params_hwc_friction_focus_noobs.json')"])

    print("[DONE] HWC + friction focus pipeline finished.")


if __name__ == "__main__":
    main()
