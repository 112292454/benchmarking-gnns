#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import re
from typing import Dict, List, Optional, Tuple


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_final_metrics(metrics_path: str) -> Optional[Dict[str, float]]:
    if not os.path.isfile(metrics_path):
        return None
    metrics: Dict[str, float] = {}
    with open(metrics_path, "r") as f:
        text = f.read()
    patterns = {
        "Test MAE": r"Test MAE:\s*([0-9.]+)",
        "Train MAE": r"Train MAE:\s*([0-9.]+)",
        "Test R²": r"Test R.:\s*([0-9.]+)",
        "Train R²": r"Train R.:\s*([0-9.]+)",
        "Best Val MAE": r"Best Val MAE:\s*([0-9.]+)",
        "Total Training Time": r"Total Training Time:\s*([0-9.]+)s",
    }
    for k, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            try:
                metrics[k] = float(m.group(1))
            except ValueError:
                pass
    return metrics if metrics else None


def summarize_to_csv_md(rows: List[Dict[str, str]], base_out_dir: str, tag: str) -> Tuple[str, str]:
    ensure_dir(base_out_dir)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(base_out_dir, f"summary_{tag}_{ts}.csv")
    md_path = os.path.join(base_out_dir, f"summary_{tag}_{ts}.md")

    # CSV
    if rows:
        # union of all keys to avoid missing-fields error
        all_keys: List[str] = []
        key_set = set()
        for r in rows:
            for k in r.keys():
                if k not in key_set:
                    key_set.add(k)
                    all_keys.append(k)
        # remove stop_mode if present
        fieldnames = [k for k in all_keys if k != "stop_mode"]
        with open(csv_path, "w", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                r2 = {k: v for k, v in r.items() if k in fieldnames}
                writer.writerow(r2)

    # Markdown
    with open(md_path, "w") as mf:
        if rows:
            # same union-of-keys and hide stop_mode in MD
            all_keys: List[str] = []
            key_set = set()
            for r in rows:
                for k in r.keys():
                    if k not in key_set and k != "stop_mode":
                        key_set.add(k)
                        all_keys.append(k)
            headers = all_keys
            mf.write("| " + " | ".join(headers) + " |\n")
            mf.write("|" + "---|" * len(headers) + "\n")
            for r in rows:
                mf.write("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |\n")
        else:
            mf.write("No results found.\n")

    return csv_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2: Analyze a sweep directory or manifest.csv (offline)")
    parser.add_argument("--sweep_dir", type=str, required=True, help="Path to the sweep directory")
    parser.add_argument(
        "--manifest",
        type=str,
        default="",
        help="Optional explicit manifest.csv path (default: <sweep_dir>/manifest.csv)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    sweep_dir = args.sweep_dir
    manifest_csv = args.manifest if args.manifest else os.path.join(sweep_dir, "manifest.csv")

    discovered = []  # List[Tuple[job_id, out_dir]]
    if os.path.isfile(manifest_csv):
        with open(manifest_csv, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                discovered.append((row.get("job_id", ""), row.get("out_dir", "")))
    else:
        # 回退：枚举 sweep_dir 下的子目录
        try:
            for name in os.listdir(sweep_dir):
                d = os.path.join(sweep_dir, name)
                if os.path.isdir(d):
                    discovered.append((name, d))
        except FileNotFoundError:
            pass

    results: List[Dict[str, str]] = []
    for job_id, job_out_dir in discovered:
        metrics_path = os.path.join(job_out_dir, "results", "final_metrics.txt")
        metrics = parse_final_metrics(metrics_path)
        row: Dict[str, str] = {
            "job_id": job_id,
            "return_code": "0" if metrics else "1",
        }
        if metrics:
            for k, v in metrics.items():
                row[k] = f"{v:.6f}"
        else:
            row["error"] = "metrics_not_found"
        results.append(row)

    tag = os.path.basename(os.path.abspath(sweep_dir)) or "sweep"
    csv_path, md_path = summarize_to_csv_md(results, sweep_dir, tag=f"{tag}")
    print(f"[I] Wrote summary:\n  CSV: {csv_path}\n  MD : {md_path}")


if __name__ == "__main__":
    main()


