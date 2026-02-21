#!/usr/bin/env python3
"""Build identification baseline XML with inertiafromgeom=true.

Rules:
- Keep kinematics and hydraulic branch structure.
- Remove explicit inertials on link1..link6 so MuJoCo derives inertia from geometry+density.
- Keep tiny inertials for balancer moving bodies for numerical validity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


TARGET_LINKS = {"link1", "link2", "link3", "link4", "link5", "link6"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="kr300_r2500_ultra_identified.xml")
    p.add_argument("--out", default="kr300_r2500_ultra_baseline_id.xml")
    args = p.parse_args()

    tree = ET.parse(args.src)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("inertiafromgeom", "true")

    default = root.find("default")
    if default is not None:
        geom = default.find("geom")
        if geom is None:
            geom = ET.SubElement(default, "geom")
        geom.set("density", "800")

    for b in root.findall(".//body"):
        name = b.get("name", "")
        if name in TARGET_LINKS:
            inertial = b.find("inertial")
            if inertial is not None:
                b.remove(inertial)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out), encoding="utf-8", xml_declaration=False)
    print(f"[baseline] wrote: {out}")


if __name__ == "__main__":
    main()

