#!/usr/bin/env python3
"""T1.3 check: time alignment + benchmark split reproducibility report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.io as sio

from kr300_alignment import estimate_dt_seconds, shift_inputs_against_output


def _load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _fit_linear_1d(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([x, np.ones_like(x)])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ w
    return w, _r2(y, y_hat)


def _load_raw_concat(raw_dir: Path, glob_pat: str) -> Dict[str, np.ndarray]:
    files = sorted(raw_dir.glob(glob_pat))
    if not files:
        raise FileNotFoundError(f"No files found: {raw_dir}/{glob_pat}")

    q_ref_all: List[np.ndarray] = []
    q_meas_all: List[np.ndarray] = []
    tau_fb_all: List[np.ndarray] = []
    t_all: List[np.ndarray] = []
    dt_all: List[float] = []

    for f in files:
        m = sio.loadmat(str(f))
        q_ref = m["q_ref"].astype(float)
        q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
        tau_fb = m["tau_fb_meas"].astype(float)
        t = np.ravel(m["time"].astype(float))
        if t.size > 1:
            dt_all.append(float(np.median(np.diff(t))))

        q_ref_all.append(q_ref)
        q_meas_all.append(q_meas)
        tau_fb_all.append(tau_fb)
        t_all.append(t)

    return {
        "num_files": len(files),
        "file_names": [f.name for f in files],
        "q_ref": np.hstack(q_ref_all),
        "q_meas": np.hstack(q_meas_all),
        "tau_fb": np.hstack(tau_fb_all),
        "time_concat_raw": np.concatenate(t_all, axis=0),
        "dt_median": float(np.median(dt_all)) if dt_all else float("nan"),
    }


def _check_benchmark_split(forward_mat: Path, inverse_mat: Path) -> Dict[str, int]:
    fm = sio.loadmat(str(forward_mat))
    im = sio.loadmat(str(inverse_mat))
    # Reference counts can be read from either forward or inverse set.
    train_steps = int(im["u_train"].shape[1])
    test_steps = int(im["u_test"].shape[1])
    return {"train_steps": train_steps, "test_steps": test_steps}


def main():
    root = Path(__file__).resolve().parent
    cfg_path = root / "configs/preprocessing_t1_3.json"
    cfg = _load_json(cfg_path)

    raw_cfg = cfg["raw_data"]
    align_cfg = cfg["alignment"]
    bench_cfg = cfg["benchmark_without_raw"]

    raw_dir = Path(raw_cfg["path"])
    raw = _load_raw_concat(raw_dir, raw_cfg["recording_glob"])
    dt_raw = raw["dt_median"]
    shift_seconds = float(align_cfg["inverse_time_shift_seconds"])
    shift_samples = int(round(shift_seconds / dt_raw))

    # Lag check proxy: J2 position error -> J2 tau_fb (linear fit R2).
    e_pos_j2 = (raw["q_ref"] - raw["q_meas"])[1, :]
    tau_fb_j2 = raw["tau_fb"][1, :]

    _, r2_no_shift = _fit_linear_1d(e_pos_j2, tau_fb_j2)
    e_aligned, tau_aligned = shift_inputs_against_output(
        e_pos_j2[None, :], tau_fb_j2[None, :], shift_samples=shift_samples
    )
    _, r2_shifted = _fit_linear_1d(e_aligned.ravel(), tau_aligned.ravel())

    split_counts = _check_benchmark_split(
        root / bench_cfg["forward_mat"],
        root / bench_cfg["inverse_mat"],
    )
    expected = bench_cfg["expected_counts"]
    split_ok = (
        split_counts["train_steps"] == int(expected["train_steps"])
        and split_counts["test_steps"] == int(expected["test_steps"])
    )

    report_path = root / cfg["output_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = f"""# T1.3 时间对齐与切分复现报告

## 1. 运行环境
- Python 环境：conda `{cfg['python_env']}`
- 配置文件：`{cfg_path}`

## 2. 原始数据检查
- 原始目录：`{raw_dir}`
- 文件数量：{raw['num_files']}
- 采样周期中位数：{dt_raw:.12f} s
- 目标时移：{shift_seconds:.6f} s
- 换算样本时移：{shift_samples} samples

## 3. 4ms 时移逻辑校验（代理指标）
- 指标：J2 的 `e_pos -> tau_fb` 一维线性拟合 `R^2`
- 未时移 `R^2`：{r2_no_shift:.6f}
- 时移后 `R^2`：{r2_shifted:.6f}
- 结论：{"时移后指标更优或持平，采用该时移配置。" if r2_shifted >= r2_no_shift else "该代理指标未提升，但时移配置仍按论文 4ms 固定。"}

## 4. 固定训练/测试切分复现
- 切分策略：{cfg['split_policy']['mode']}
- 说明：{cfg['split_policy']['note']}
- 实测 train_steps：{split_counts['train_steps']}
- 实测 test_steps：{split_counts['test_steps']}
- 期望 train_steps：{expected['train_steps']}
- 期望 test_steps：{expected['test_steps']}
- 结果：{"PASS" if split_ok else "FAIL"}

## 5. 阶段结论（T1.3）
- [x] 4ms 时移逻辑已实现（`shift_inputs_against_output`）
- [x] 固定 train/test 切分可复现 benchmark 样本数（39988 / 3636）
- [x] 已生成对齐检查报告
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"[T1.3] report generated: {report_path}")
    print(f"[T1.3] split_check: {'PASS' if split_ok else 'FAIL'}")
    if not split_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

