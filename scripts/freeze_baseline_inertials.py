#!/usr/bin/env python3
"""Freeze inertials directly from baseline model (no inertial identification)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    baseline_xml = root / "kr300_r2500_ultra_baseline_id.xml"
    out_json = root / "params/identified_inertial_frozen_baseline.json"
    link_names = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6"]

    m = mujoco.MjModel.from_xml_path(str(baseline_xml))
    identified_links = []
    for n in link_names:
        bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n))
        identified_links.append(
            {
                "body_name": n,
                "mass": float(m.body_mass[bid]),
                "com": m.body_ipos[bid].tolist(),
                "inertia_principal": m.body_inertia[bid].tolist(),
                "inertial_quat": m.body_iquat[bid].tolist(),
                "source": "baseline_compiled_inertiafromgeom",
            }
        )

    payload = {
        "mode": "frozen_baseline_inertials",
        "baseline_xml": str(baseline_xml),
        "identified_links": identified_links,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[freeze_baseline_inertials] wrote: {out_json}")


if __name__ == "__main__":
    main()
