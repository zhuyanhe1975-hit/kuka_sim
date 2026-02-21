#!/usr/bin/env python3
"""KR300 Engineering CLI entry points.

Commands:
- run_id: run inverse-dynamics validation suite (T4.1)
- fit_params: run parameter fitting pipelines (T3.2 + PD identification)
- eval_model: build engineering metrics report (T4.2)
- train_residual: train transformer residual model
- eval_residual: run residual-aware evaluations
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from identify_pd import run_identification as run_pd_identification
from identify_pd import write_outputs as write_pd_outputs
from kr300_param_fit import run_fit as run_dyn_fit
from kr300_residual_train import run_train as run_residual_train
from t4_2_build_metrics_report import main as build_metrics_main
from validate_t4_1 import run_validation, write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KR300 Engineering CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit_params", help="Run parameter fitting pipelines.")
    p_fit.add_argument(
        "--dyn-config",
        default="configs/fit_params_t3_2_noobs.json",
        help="Dynamics fit config path.",
    )
    p_fit.add_argument(
        "--pd-config",
        default="configs/pd_identification.json",
        help="PD identification config path.",
    )

    p_run = sub.add_parser("run_id", help="Run inverse-dynamics validation suite.")
    p_run.add_argument(
        "--raw-dir",
        default="/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data",
        help="Raw dataset directory.",
    )
    p_run.add_argument(
        "--out-json",
        default="reports/t4_1_validation_noobs.json",
        help="Validation JSON report output path.",
    )
    p_run.add_argument(
        "--out-md",
        default="reports/t4_1_validation_noobs.md",
        help="Validation markdown report output path.",
    )

    sub.add_parser("eval_model", help="Build engineering metrics report (T4.2).")
    p_res = sub.add_parser("train_residual", help="Train residual transformer model.")
    p_res.add_argument(
        "--residual-config",
        default="configs/residual_noobs_transformer.json",
        help="Residual training config path.",
    )
    sub.add_parser("eval_residual", help="Run residual evaluation and metrics.")
    return parser


def cmd_fit_params(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    dyn_cfg = Path(args.dyn_config)
    pd_cfg = Path(args.pd_config)
    if not dyn_cfg.is_absolute():
        dyn_cfg = root / dyn_cfg
    if not pd_cfg.is_absolute():
        pd_cfg = root / pd_cfg

    run_dyn_fit(dyn_cfg)
    pd_result = run_pd_identification(pd_cfg)
    write_pd_outputs(pd_result, pd_cfg)
    print(f"[CLI:fit_params] dynamics config: {dyn_cfg}")
    print(f"[CLI:fit_params] pd config: {pd_cfg}")
    print("[CLI:fit_params] done")
    return 0


def cmd_run_id(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    if not out_json.is_absolute():
        out_json = root / out_json
    if not out_md.is_absolute():
        out_md = root / out_md

    result = run_validation(args.raw_dir)
    write_reports(result, out_json, out_md)
    print(f"[CLI:run_id] wrote {out_json}")
    print(f"[CLI:run_id] wrote {out_md}")
    print(f"[CLI:run_id] overall={result['overall_status']}")
    return 0


def cmd_eval_model(_: argparse.Namespace) -> int:
    build_metrics_main()
    print("[CLI:eval_model] done")
    return 0


def cmd_train_residual(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    cfg = Path(args.residual_config)
    if not cfg.is_absolute():
        cfg = root / cfg
    result = run_residual_train(cfg)
    print(f"[CLI:train_residual] config: {cfg}")
    print(f"[CLI:train_residual] model: {result['model_path']}")
    return 0


def cmd_eval_residual(_: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(root / "scripts/eval_identified_xml_vs_real.py")], check=True)
    build_metrics_main()
    print("[CLI:eval_residual] done")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "fit_params":
        return cmd_fit_params(args)
    if args.command == "run_id":
        return cmd_run_id(args)
    if args.command == "eval_model":
        return cmd_eval_model(args)
    if args.command == "train_residual":
        return cmd_train_residual(args)
    if args.command == "eval_residual":
        return cmd_eval_residual(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
