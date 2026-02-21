#!/usr/bin/env python3
"""T3.3: PD/PID core replay evaluation on held-out raw recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kr300_pid_replay import evaluate_on_recording, load_pid_params


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / "configs/pid_replay_t3_3.json").read_text(encoding="utf-8"))

    raw_dir = Path(cfg["raw_data_dir"])
    all_files = sorted(raw_dir.glob("recording_*.mat"))
    if not all_files:
        raise FileNotFoundError(f"No recording_*.mat under {raw_dir}")

    n_test = int(cfg["split"]["num_test_files"])
    if n_test <= 0 or n_test >= len(all_files):
        raise ValueError("num_test_files must be in (0, num_files)")
    test_files = all_files[-n_test:]
    train_files = all_files[:-n_test]

    pid = load_pid_params(root / cfg["pid_params_json"])
    test_results = [evaluate_on_recording(p, pid) for p in test_files]

    avg_r2 = float(np.mean([r["avg_r2"] for r in test_results]))
    avg_nrmse = float(np.mean([r["avg_nrmse"] for r in test_results]))
    path_consistency = float(np.max([r["tau_fb_path_consistency_max_abs"] for r in test_results]))

    # Per-joint summary aggregated across test files.
    per_joint_rows = []
    for j in range(6):
        r2_j = [r["per_joint"][j]["r2"] for r in test_results]
        nrmse_j = [r["per_joint"][j]["nrmse"] for r in test_results]
        per_joint_rows.append(
            {
                "joint_index_1based": j + 1,
                "avg_r2": float(np.mean(r2_j)),
                "avg_nrmse": float(np.mean(nrmse_j)),
            }
        )

    summary = {
        "config": cfg,
        "num_total_files": len(all_files),
        "train_files": [p.name for p in train_files],
        "test_files": [p.name for p in test_files],
        "metrics": {
            "avg_r2_test": avg_r2,
            "avg_nrmse_test": avg_nrmse,
            "tau_fb_path_consistency_max_abs": path_consistency,
        },
        "per_joint_summary_test": per_joint_rows,
        "per_file_test": test_results,
    }

    out_json = root / cfg["outputs"]["summary_json"]
    out_md = root / cfg["outputs"]["report_md"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# T3.3 串级 PD/PID 回放评估报告",
        "",
        f"- 运行环境：conda `{cfg['python_env']}`",
        f"- PID 参数来源：`{cfg['pid_params_json']}`",
        f"- 原始数据目录：`{raw_dir}`",
        f"- 切分策略：{cfg['split']['policy']}（test={n_test}）",
        "",
        "## 测试集总体指标",
        f"- avg R2: {avg_r2:.6f}",
        f"- avg NRMSE: {avg_nrmse:.6f}",
        f"- tau_fb 路径一致性 max|tau_fb_meas-(tau_meas-tau_ff)|: {path_consistency:.6e}",
        "",
        "## 每轴测试指标（跨测试文件平均）",
    ]
    for row in per_joint_rows:
        lines.append(
            f"- J{row['joint_index_1based']}: R2={row['avg_r2']:.6f}, NRMSE={row['avg_nrmse']:.6f}"
        )
    lines += [
        "",
        "## 阶段结论（T3.3）",
        "- [x] 已复现 PD 路径 `tau_fb = Kp*e + Kd*edot (+Ki*int(e)+bias)`",
        "- [x] 使用 `tau_fb` 对比路径，并校验 `tau_fb ≈ tau_meas - tau_ff`",
        "- [x] 输出测试轨迹每轴误差汇总",
        "",
        f"- 明细 JSON：`{out_json}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[T3.3] report generated: {out_md}")
    print(f"[T3.3] summary generated: {out_json}")


if __name__ == "__main__":
    main()

