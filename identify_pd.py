#!/usr/bin/env python3
"""PD identification mainline with explicit train/test split and reproducible report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = float(np.std(y_true))
    return rmse / denom if denom > 1e-12 else 0.0


def select_sample_indices(total_steps: int, sample_size: int, seed: int) -> np.ndarray:
    """Deterministic sample indices helper (v2 pipeline utility)."""
    n = min(int(total_steps), int(sample_size))
    if n <= 0:
        raise ValueError("sample_size/total_steps must be > 0")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(int(total_steps), size=n, replace=False))


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _load_split_files(raw_dir: Path, num_test_files: int) -> tuple[list[Path], list[Path]]:
    files = sorted(raw_dir.glob("recording_*.mat"))
    if len(files) <= num_test_files:
        raise ValueError("Not enough files for requested test split")
    return files[:-num_test_files], files[-num_test_files:]


def _build_arrays(files: list[Path]) -> dict[str, np.ndarray]:
    q_ref_all = []
    q_meas_all = []
    qd_ref_all = []
    qd_meas_all = []
    tau_fb_all = []
    dt_list = []

    for p in files:
        m = sio.loadmat(str(p))
        q_meas, qd_meas = _stack_joint_side_measurement(m)
        q_ref = m["q_ref"].astype(float)
        qd_ref = m["qd_ref"].astype(float)
        tau_fb = m["tau_fb_meas"].astype(float)
        t = np.ravel(m["time"].astype(float))
        if t.size > 1:
            dt_list.append(float(np.median(np.diff(t))))

        q_ref_all.append(q_ref)
        q_meas_all.append(q_meas)
        qd_ref_all.append(qd_ref)
        qd_meas_all.append(qd_meas)
        tau_fb_all.append(tau_fb)

    if not q_ref_all:
        raise ValueError("No data loaded from files")

    return {
        "q_ref": np.deg2rad(np.hstack(q_ref_all)),
        "q_meas": np.deg2rad(np.hstack(q_meas_all)),
        "qd_ref": np.deg2rad(np.hstack(qd_ref_all)),
        "qd_meas": np.deg2rad(np.hstack(qd_meas_all)),
        "tau_fb": np.hstack(tau_fb_all),
        "dt": float(np.median(dt_list)) if dt_list else 0.004,
    }


def _design_matrix(e: np.ndarray, edot: np.ndarray, dt: float, model_type: str) -> np.ndarray:
    cols = [e, edot]
    if model_type == "pid":
        eint = np.cumsum(e) * dt
        cols.append(eint)
    cols.append(np.ones_like(e))  # bias
    return np.column_stack(cols)


def _fit_joint_with_lag(
    e_train: np.ndarray,
    edot_train: np.ndarray,
    y_train: np.ndarray,
    e_test: np.ndarray,
    edot_test: np.ndarray,
    y_test: np.ndarray,
    dt: float,
    model_type: str,
    max_lag_samples: int,
    ridge_lambda: float,
) -> dict[str, Any]:
    best = None
    for lag in range(max_lag_samples + 1):
        if lag > 0:
            e_tr = e_train[:-lag]
            ed_tr = edot_train[:-lag]
            y_tr = y_train[lag:]
            e_te = e_test[:-lag]
            ed_te = edot_test[:-lag]
            y_te = y_test[lag:]
        else:
            e_tr, ed_tr, y_tr = e_train, edot_train, y_train
            e_te, ed_te, y_te = e_test, edot_test, y_test

        X_tr = _design_matrix(e_tr, ed_tr, dt, model_type=model_type)
        X_te = _design_matrix(e_te, ed_te, dt, model_type=model_type)

        A = X_tr.T @ X_tr + float(ridge_lambda) * np.eye(X_tr.shape[1])
        b = X_tr.T @ y_tr
        w = np.linalg.solve(A, b)

        yhat_tr = X_tr @ w
        yhat_te = X_te @ w

        rec = {
            "lag_samples": lag,
            "weights": w,
            "train_r2": r2_score(y_tr, yhat_tr),
            "train_nrmse": nrmse(y_tr, yhat_tr),
            "test_r2": r2_score(y_te, yhat_te),
            "test_nrmse": nrmse(y_te, yhat_te),
            "num_train": int(y_tr.size),
            "num_test": int(y_te.size),
        }
        if best is None or rec["train_r2"] > best["train_r2"]:
            best = rec

    if best is None:
        raise RuntimeError("No lag candidate produced valid fit")
    return best


def run_identification(config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_dir = Path(cfg["raw_data_dir"])
    num_test_files = int(cfg["split"]["num_test_files"])
    train_files, test_files = _load_split_files(raw_dir, num_test_files)

    tr = _build_arrays(train_files)
    te = _build_arrays(test_files)
    dt = tr["dt"]

    e_tr = tr["q_ref"] - tr["q_meas"]
    ed_tr = tr["qd_ref"] - tr["qd_meas"]
    y_tr = tr["tau_fb"]
    e_te = te["q_ref"] - te["q_meas"]
    ed_te = te["qd_ref"] - te["qd_meas"]
    y_te = te["tau_fb"]

    model_type = cfg["model"]["type"].lower()
    if model_type not in {"pd", "pid"}:
        raise ValueError("model.type must be pd or pid")
    max_lag = int(cfg["model"]["max_lag_samples"])
    ridge_lambda = float(cfg["model"]["ridge_lambda"])

    joint_results = []
    for j in range(6):
        best = _fit_joint_with_lag(
            e_train=e_tr[j],
            edot_train=ed_tr[j],
            y_train=y_tr[j],
            e_test=e_te[j],
            edot_test=ed_te[j],
            y_test=y_te[j],
            dt=dt,
            model_type=model_type,
            max_lag_samples=max_lag,
            ridge_lambda=ridge_lambda,
        )
        w = best["weights"]
        if model_type == "pid":
            kp, kd, ki, bias = map(float, w)
        else:
            kp, kd, bias = map(float, w)
            ki = 0.0

        joint_results.append(
            {
                "joint_index_1based": j + 1,
                "best_lag_samples": int(best["lag_samples"]),
                "best_lag_seconds": float(best["lag_samples"] * dt),
                "kp_Nm_per_rad": kp,
                "kd_Nm_per_rad_per_s": kd,
                "ki_Nm_per_rad_s": ki,
                "bias_Nm": bias,
                "train_r2": float(best["train_r2"]),
                "train_nrmse": float(best["train_nrmse"]),
                "test_r2": float(best["test_r2"]),
                "test_nrmse": float(best["test_nrmse"]),
                "num_train": int(best["num_train"]),
                "num_test": int(best["num_test"]),
            }
        )

    avg = {
        "train_r2": float(np.mean([x["train_r2"] for x in joint_results])),
        "train_nrmse": float(np.mean([x["train_nrmse"] for x in joint_results])),
        "test_r2": float(np.mean([x["test_r2"] for x in joint_results])),
        "test_nrmse": float(np.mean([x["test_nrmse"] for x in joint_results])),
    }

    out = {
        "config_path": str(cfg_path),
        "model_type": model_type,
        "dt_seconds": dt,
        "train_files": [p.name for p in train_files],
        "test_files": [p.name for p in test_files],
        "joint_results": joint_results,
        "avg_metrics": avg,
    }
    return out


def write_outputs(result: dict[str, Any], config_path: str | Path) -> tuple[Path, Path]:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent
    out_json = Path(cfg["outputs"]["json"])
    out_md = Path(cfg["outputs"]["report_md"])
    if not out_json.is_absolute():
        out_json = root / out_json
    if not out_md.is_absolute():
        out_md = root / out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    avg = result["avg_metrics"]
    lines = [
        "# PD 参数辨识报告",
        "",
        f"- 配置：`{config_path}`",
        f"- 模型：`{result['model_type'].upper()}`",
        f"- dt：{result['dt_seconds']:.6f} s",
        f"- 训练文件数：{len(result['train_files'])}",
        f"- 测试文件数：{len(result['test_files'])}",
        "",
        "## 总体指标（按关节平均）",
        f"- Train R2: {avg['train_r2']:.6f}",
        f"- Train NRMSE: {avg['train_nrmse']:.6f}",
        f"- Test R2: {avg['test_r2']:.6f}",
        f"- Test NRMSE: {avg['test_nrmse']:.6f}",
        "",
        "## 每轴结果",
    ]
    for r in result["joint_results"]:
        lines.append(
            f"- J{r['joint_index_1based']}: lag={r['best_lag_samples']}, "
            f"train(R2={r['train_r2']:.4f},NRMSE={r['train_nrmse']:.4f}), "
            f"test(R2={r['test_r2']:.4f},NRMSE={r['test_nrmse']:.4f})"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_json, out_md


def main():
    root = Path(__file__).resolve().parent
    cfg_path = root / "configs/pd_identification.json"
    result = run_identification(cfg_path)
    out_json, out_md = write_outputs(result, cfg_path)
    print(f"[PD_MAIN] wrote json: {out_json}")
    print(f"[PD_MAIN] wrote report: {out_md}")
    print(f"[PD_MAIN] avg test R2={result['avg_metrics']['test_r2']:.6f}, test NRMSE={result['avg_metrics']['test_nrmse']:.6f}")


if __name__ == "__main__":
    main()
