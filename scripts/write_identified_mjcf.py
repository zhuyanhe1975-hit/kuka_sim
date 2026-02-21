#!/usr/bin/env python3
"""Write a dynamics-identified MJCF from identified inertial parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def _fmt_vec3(x: list[float]) -> str:
    return " ".join(f"{float(v):.12g}" for v in x)


def _set_or_insert_inertial(
    body_elem: ET.Element,
    mass: float,
    com: list[float],
    inertia: list[float],
    iquat: list[float] | None = None,
) -> None:
    inertial = body_elem.find("inertial")
    if inertial is None:
        inertial = ET.Element("inertial")
        body_elem.insert(0, inertial)
    inertial.set("pos", _fmt_vec3(com))
    inertial.set("mass", f"{float(mass):.12g}")
    inertial.set("diaginertia", _fmt_vec3(inertia))
    if iquat is not None:
        inertial.set("quat", _fmt_vec3(iquat))
    elif "quat" in inertial.attrib:
        # Remove stale quat only if not explicitly provided by identified params.
        del inertial.attrib["quat"]


def _ensure_child(parent: ET.Element, tag: str) -> ET.Element:
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    return child


def _upsert_numeric(custom_elem: ET.Element, name: str, value: float | str) -> None:
    for n in custom_elem.findall("numeric"):
        if n.get("name") == name:
            n.set("data", str(value))
            return
    ET.SubElement(custom_elem, "numeric", {"name": name, "data": str(value)})


def _write_hwc_custom_params(root: ET.Element, hwc_json: Path) -> None:
    obj = json.loads(hwc_json.read_text(encoding="utf-8"))
    p = obj["identified_equivalent_params"]
    g = obj["geometry"]
    custom = _ensure_child(root, "custom")
    for n in list(custom.findall("numeric")):
        if n.get("name") == "hwc_source_json":
            custom.remove(n)
    _upsert_numeric(custom, "hwc_alpha_equiv", float(p["alpha"]))
    _upsert_numeric(custom, "hwc_beta_equiv", float(p["beta"]))
    _upsert_numeric(custom, "hwc_q2_offset_rad", float(p.get("q2_offset", 0.0)))
    _upsert_numeric(custom, "hwc_geom_D_m", float(g["D"]))
    _upsert_numeric(custom, "hwc_geom_k_m", float(g["k"]))
    _upsert_numeric(custom, "hwc_geom_l_m", float(g["l"]))


def _write_friction_custom_params(root: ET.Element, friction_json: Path) -> None:
    obj = json.loads(friction_json.read_text(encoding="utf-8"))
    fp = obj["friction_params"]
    custom = _ensure_child(root, "custom")

    def vec(name: str, arr) -> None:
        _upsert_numeric(custom, name, " ".join(f"{float(v):.12g}" for v in arr))

    vec("fric_tau_c", fp["tau_c"])
    vec("fric_b_viscous", fp["b_viscous"])
    vec("fric_sign_smooth", fp["sign_smooth"])
    if fp.get("tau_static") is not None:
        vec("fric_tau_static", fp["tau_static"])
    if fp.get("v_stribeck") is not None:
        vec("fric_v_stribeck", fp["v_stribeck"])


def _write_friction_to_joint_attrs(root: ET.Element, friction_json: Path) -> None:
    """Write friction parameters into MJCF joint attributes.

    Mapping (engineering approximation):
    - joint damping     <- b_viscous
    - joint frictionloss <- tau_c
    """
    obj = json.loads(friction_json.read_text(encoding="utf-8"))
    fp = obj["friction_params"]
    tau_c = [float(v) for v in fp["tau_c"]]
    b_vis = [float(v) for v in fp["b_viscous"]]
    for i in range(6):
        jname = f"joint{i+1}"
        found = False
        for j in root.findall(".//joint"):
            if j.get("name") == jname:
                j.set("damping", f"{b_vis[i]:.12g}")
                j.set("frictionloss", f"{tau_c[i]:.12g}")
                # keep armature explicitly neutral unless identified elsewhere
                if "armature" not in j.attrib:
                    j.set("armature", "0")
                found = True
                break
        if not found:
            raise ValueError(f"Joint not found while writing friction params: {jname}")


def _clean_guessed_joint_dynamics(root: ET.Element) -> None:
    # 1) Global joint defaults -> ideal (identified dynamics are handled externally).
    default = root.find("default")
    if default is not None:
        j = default.find("joint")
        if j is not None:
            j.set("damping", "0")
            j.set("armature", "0")
            j.set("frictionloss", "0")
    # 2) balancer_slide remains only a geometric/constraint branch joint.
    for j in root.findall(".//joint"):
        if j.get("name") == "balancer_slide":
            for k in ("damping", "armature", "frictionloss"):
                if k in j.attrib:
                    del j.attrib[k]


def _enforce_no_guessed_dynamics(root: ET.Element) -> None:
    # 1) Disable geom-driven inertia inference.
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("inertiafromgeom", "false")
    # 2) Remove guessed density from default geom.
    default = root.find("default")
    if default is not None:
        g = default.find("geom")
        if g is not None and "density" in g.attrib:
            del g.attrib["density"]


def _ensure_min_inertial_for_balancer_branch(root: ET.Element) -> None:
    """MuJoCo requires positive mass/inertia for moving bodies.

    Keep balancer branch as near-massless visual/constraint branch with tiny, fixed inertials.
    """
    min_inertials = {
        "balancer_cylinder": {"pos": "0 0 0", "mass": "0.05", "diaginertia": "1e-4 1e-4 1e-4"},
        "balancer_rod": {"pos": "0 0 0", "mass": "0.02", "diaginertia": "5e-5 5e-5 5e-5"},
    }
    for body in root.findall(".//body"):
        name = body.get("name", "")
        if name not in min_inertials:
            continue
        inertial = body.find("inertial")
        if inertial is None:
            inertial = ET.Element("inertial", min_inertials[name])
            body.insert(0, inertial)
        else:
            inertial.attrib.update(min_inertials[name])


def write_identified_mjcf(base_xml: Path, identified_json: Path, out_xml: Path) -> None:
    obj = json.loads(identified_json.read_text(encoding="utf-8"))
    if "identified_bodies" in obj:
        bodies = {b["body_name"]: b for b in obj["identified_bodies"]}
    elif "identified_links" in obj:
        bodies = {b["body_name"]: b for b in obj["identified_links"]}
    else:
        raise KeyError("identified_json must contain `identified_bodies` or `identified_links`")

    tree = ET.parse(str(base_xml))
    root = tree.getroot()
    for body_elem in root.findall(".//body"):
        name = body_elem.get("name", "")
        if name in bodies:
            b = bodies[name]
            _set_or_insert_inertial(
                body_elem=body_elem,
                mass=float(b["mass"]),
                com=[float(v) for v in b["com"]],
                inertia=[float(v) for v in b["inertia_principal"]],
                iquat=None if b.get("inertial_quat") is None else [float(v) for v in b["inertial_quat"]],
            )
    _clean_guessed_joint_dynamics(root)
    _enforce_no_guessed_dynamics(root)
    _ensure_min_inertial_for_balancer_branch(root)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_xml), encoding="utf-8", xml_declaration=False)


def write_identified_mjcf_with_hwc(
    base_xml: Path,
    identified_json: Path,
    out_xml: Path,
    hwc_json: Path | None,
    friction_json: Path | None = None,
    write_friction_to_joints: bool = False,
) -> None:
    write_identified_mjcf(base_xml=base_xml, identified_json=identified_json, out_xml=out_xml)
    if hwc_json is None and friction_json is None:
        return
    tree = ET.parse(str(out_xml))
    root = tree.getroot()
    if hwc_json is not None:
        _write_hwc_custom_params(root, hwc_json)
    if friction_json is not None:
        _write_friction_custom_params(root, friction_json)
        if write_friction_to_joints:
            _write_friction_to_joint_attrs(root, friction_json)
    tree.write(str(out_xml), encoding="utf-8", xml_declaration=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write identified MJCF inertial parameters into XML.")
    parser.add_argument(
        "--base-xml",
        default="kr300_r2500_ultra_good.xml",
        help="Base MJCF path (default: kr300_r2500_ultra_good.xml)",
    )
    parser.add_argument(
        "--identified-json",
        default="params/identified_inertial_tau_ff.json",
        help="Identified inertial parameter json",
    )
    parser.add_argument(
        "--out-xml",
        default="kr300_r2500_ultra_identified.xml",
        help="Output MJCF path",
    )
    parser.add_argument(
        "--hwc-json",
        default="params/identified_hwc_tau_ff.json",
        help="Optional HWC identified json. If exists, write into <custom><numeric>.",
    )
    parser.add_argument(
        "--friction-json",
        default="params/identified_params_hwc_friction_focus.json",
        help="Optional friction identified json. If exists, write into <custom><numeric>.",
    )
    parser.add_argument(
        "--friction-to-joints",
        action="store_true",
        help="Also write friction params into joint damping/frictionloss attributes for joint1..joint6.",
    )
    args = parser.parse_args()
    hwc_json = Path(args.hwc_json)
    hwc_json_use = hwc_json if hwc_json.exists() else None
    fric_json = Path(args.friction_json)
    fric_json_use = fric_json if fric_json.exists() else None
    write_identified_mjcf_with_hwc(
        base_xml=Path(args.base_xml),
        identified_json=Path(args.identified_json),
        out_xml=Path(args.out_xml),
        hwc_json=hwc_json_use,
        friction_json=fric_json_use,
        write_friction_to_joints=bool(args.friction_to_joints),
    )
    print(f"[write_identified_mjcf] wrote: {args.out_xml}")
    if hwc_json_use is not None:
        print(f"[write_identified_mjcf] embedded HWC params from: {hwc_json_use}")
    if fric_json_use is not None:
        print(f"[write_identified_mjcf] embedded friction params from: {fric_json_use}")


if __name__ == "__main__":
    main()
