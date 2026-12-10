"""Run the analysis from data/raw_convenience only: 06 → 07 → 08 notebooks, then the checks and the dashboard export.

Each step reuses its cache when the inputs did not change, so a rerun is fast. 05 (EDA notebook) is not part of
the pipeline: it documents the design decisions and needs EDA-only caches.

Run: .venv/Scripts/python.exe tools/run_pipeline.py [--from STEP]   e.g. --from decision_checks
"""

from pathlib import Path
import argparse
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RAW = ["pos_data*.parquet", "B5*.xlsx", "B4_ITEM_DV_INFO.csv", "B3_OLN_ODR_DLVR.csv", "A7_NP_ITEM_INFO.csv"]
STEPS = [
    ("06", ["-m", "nbconvert", "--execute", "--to", "notebook", "--inplace", "notebooks/06_causal_estimation.ipynb"]),
    ("07", ["-m", "nbconvert", "--execute", "--to", "notebook", "--inplace", "notebooks/07_homeshop_proxy_experiments.ipynb"]),
    ("08", ["-m", "nbconvert", "--execute", "--to", "notebook", "--inplace", "notebooks/08_causal_model.ipynb"]),
    ("decision_checks", ["tools/decision_checks.py"]),
    ("method_checks", ["tools/method_checks.py"]),
    ("advanced_checks", ["tools/advanced_checks.py"]),
    ("export_dashboard", ["tools/export_md_dashboard.py"]),
]
# One-off experiment scripts behind docs/실험결과_기록.md 5~8장, 12.1, 3장 E4의 민감도, 14장. They read the 07 · 08 outputs.
OPTIONAL = ["slot_feature_check", "interview_checks", "within_sku_checks", "verify_findings", "model_upgrade_check",
            "cost_ratio_feature_check", "free_unit_check", "extra_experiments"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", default="06", choices=[s for s, _ in STEPS])
    parser.add_argument("--with-optional", action="store_true", help="also rerun the one-off experiment scripts")
    args = parser.parse_args()
    missing = [p for p in RAW if not list((ROOT / "data/raw_convenience").glob(p))]
    if missing:
        sys.exit(f"data/raw_convenience 에 없는 원천 파일: {missing}")
    names = [s for s, _ in STEPS]
    steps = STEPS[names.index(args.start):] + ([(n, [f"tools/{n}.py"]) for n in OPTIONAL] if args.with_optional else [])
    for name, cmd in steps:
        t = time.time()
        print(f"[{name}] 시작", flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        print(f"[{name}] 완료 {time.time() - t:.0f}초", flush=True)


if __name__ == "__main__":
    main()
