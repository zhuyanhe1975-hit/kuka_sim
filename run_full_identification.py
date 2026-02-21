#!/usr/bin/env python3
"""Run full identification pipeline based on current identified MJCF."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any


def _run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    root = Path(__file__).resolve().parent
    py = ["conda", "run", "-n", "nerd_py310", "python"]

    # 1) Inertial identification on current identified xml
    _run(py + ["kr300_inertial_identification.py"])
    # 2) Rewrite identified xml with updated inertials + no guessed dynamics + HWC custom params
    _run(py + ["scripts/write_identified_mjcf.py", "--base-xml", "kr300_r2500_ultra_identified.xml", "--out-xml", "kr300_r2500_ultra_identified.xml"])
    # 3) HWC equivalent identification
    _run(py + ["kr300_hwc_identification.py"])
    # 4) Rewrite xml again to embed latest HWC params
    _run(py + ["scripts/write_identified_mjcf.py", "--base-xml", "kr300_r2500_ultra_identified.xml", "--out-xml", "kr300_r2500_ultra_identified.xml"])
    # 5) Friction/drivetrain fit
    _run(py + ["kr300_param_fit.py"])
    # 6) PD identification
    _run(py + ["identify_pd.py"])

    inertial = _read_json(root / "params/identified_inertial_tau_ff.json")
    hwc = _read_json(root / "params/identified_hwc_tau_ff.json")
    dyn = _read_json(root / "params/identified_params_t3_2.json")
    pd = _read_json(root / "identified_pd.json")

    summary = {
        "pipeline": "full_identification_based_on_identified_xml",
        "xml": str(root / "kr300_r2500_ultra_identified.xml"),
        "outputs": {
            "inertial_json": "params/identified_inertial_tau_ff.json",
            "hwc_json": "params/identified_hwc_tau_ff.json",
            "dynamics_json": "params/identified_params_t3_2.json",
            "pd_json": "identified_pd.json",
        },
        "key_metrics": {
            "inertial_rmse_before": inertial["metrics"]["rmse_joint_before_fit"],
            "inertial_rmse_after": inertial["metrics"]["rmse_joint_after_fit"],
            "hwc_rmse_before": hwc["metrics"]["rmse_before_fit"],
            "hwc_rmse_after": hwc["metrics"]["rmse_after_fit"],
            "hwc_ratio_median_after": hwc["metrics"]["ratio_stats_after"]["median_abs_tauhwc_over_abs_gj2"],
            "dyn_rmse_before": dyn["metrics"]["rmse_joint_before_fit"],
            "dyn_rmse_after": dyn["metrics"]["rmse_joint_after_fit"],
            "dyn_rmse_after_obs": dyn["metrics"]["rmse_joint_after_obs_layer"],
            "pd_avg_r2": pd["avg_metrics"]["test_r2"],
            "pd_avg_nrmse": pd["avg_metrics"]["test_nrmse"],
        },
    }

    out_json = root / "reports/full_identification_summary.json"
    out_md = root / "reports/full_identification_summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# 全量辨识汇总（基于 kr300_r2500_ultra_identified.xml）",
        "",
        f"- XML: `{summary['xml']}`",
        "",
        "## 关键指标",
        f"- 惯性辨识 RMSE: {summary['key_metrics']['inertial_rmse_before']:.6f} -> {summary['key_metrics']['inertial_rmse_after']:.6f}",
        f"- HWC 辨识 RMSE: {summary['key_metrics']['hwc_rmse_before']:.6f} -> {summary['key_metrics']['hwc_rmse_after']:.6f}",
        f"- HWC 量级比中位数 |tau_hwc|/|g_j2|: {summary['key_metrics']['hwc_ratio_median_after']:.6f}",
        f"- 传动/摩擦辨识 RMSE: {summary['key_metrics']['dyn_rmse_before']:.6f} -> {summary['key_metrics']['dyn_rmse_after']:.6f}",
        f"- 观测层后 RMSE: {summary['key_metrics']['dyn_rmse_after_obs']:.6f}",
        f"- PD 测试平均 R2: {summary['key_metrics']['pd_avg_r2']:.6f}",
        f"- PD 测试平均 NRMSE: {summary['key_metrics']['pd_avg_nrmse']:.6f}",
        "",
        f"- 机器可读：`{out_json}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[FULL] wrote: {out_json}")
    print(f"[FULL] wrote: {out_md}")


if __name__ == "__main__":
    main()

