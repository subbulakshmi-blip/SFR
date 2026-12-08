"""Run the full experimental pipeline in order.

    python run_all.py                     # data -> training -> comparisons -> SHAP
    python run_all.py --skip-search       # no wavelet / hyper-parameter search
    python run_all.py --with-blockchain   # also run the ledger benchmark (node required)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"


def run(name, *args):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
    subprocess.run([sys.executable, str(SCRIPTS / name), *args], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--with-blockchain", action="store_true")
    ap.add_argument("--rpc", default="http://127.0.0.1:8545")
    ap.add_argument("--eth-eur", default=None)
    a = ap.parse_args()

    run("01_data_audit_and_eda.py")
    run("02_train_sifrnet.py", *(["--skip-search"] if a.skip_search else []))
    run("03_feature_configurations.py")
    run("04_ablation_study.py")
    run("05_baseline_comparison.py")
    run("06_shap_explainability.py")
    if a.with_blockchain:
        extra = ["--rpc", a.rpc] + (["--eth-eur", a.eth_eur] if a.eth_eur else [])
        run("07_blockchain_benchmark.py", *extra)
