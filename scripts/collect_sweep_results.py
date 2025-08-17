#!/usr/bin/env python3
import argparse
import csv
import os
import re
import datetime as dt
from typing import Dict, List, Tuple


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_metrics_file(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not os.path.isfile(path):
        return out
    text = open(path, 'r').read()
    patterns = {
        # regression keys
        'Test MAE': r'Test MAE:\s*([0-9.]+)',
        'Train MAE': r'Train MAE:\s*([0-9.]+)',
        'Test R²': r'Test R.\s*:?\s*([0-9.]+)',
        'Train R²': r'Train R.\s*:?\s*([0-9.]+)',
        'Best Val MAE': r'Best Val MAE:\s*([0-9.]+)',
        'Total Training Time': r'Total Training Time:\s*([0-9.]+)s',
        # classification keys
        'Test Accuracy': r'Test Accuracy:\s*([0-9.]+)',
        'Train Accuracy': r'Train Accuracy:\s*([0-9.]+)',
    }
    for k, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[k] = m.group(1)
    return out


def collect_from_manifest(manifest_csv: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(manifest_csv, 'r') as f:
        reader = csv.DictReader(f)
        for r in reader:
            out_dir = r['out_dir']
            metrics_path = os.path.join(out_dir, 'results', 'final_metrics.txt')
            metrics = parse_metrics_file(metrics_path)
            # keep only analysis-friendly columns (drop paths/commands)
            keep = {
                'job_id': r.get('job_id', ''),
                'dataset': r.get('dataset', ''),
                'model': r.get('model', ''),
                'base_model': r.get('base_model', ''),
                'ratio': r.get('ratio', ''),
                'seed': r.get('seed', ''),
            }
            keep.update(metrics)
            rows.append(keep)
    return rows


def collect_from_dir(prefix_dir: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for root, dirs, files in os.walk(prefix_dir):
        if 'final_metrics.txt' in files:
            metrics_path = os.path.join(root, 'final_metrics.txt')
            job_dir = os.path.dirname(root)
            # derive a compact job_id from directory name; do not include raw paths
            row = {'job_id': os.path.basename(job_dir)}
            row.update(parse_metrics_file(metrics_path))
            rows.append(row)
    return rows


def write_summary(rows: List[Dict[str, str]], out_dir: str, tag: str) -> Tuple[str, str]:
    ensure_dir(out_dir)
    ts = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(out_dir, f'collected_{tag}_{ts}.csv')
    md_path = os.path.join(out_dir, f'collected_{tag}_{ts}.md')
    if rows:
        keys: List[str] = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        with open(csv_path, 'w', newline='') as cf:
            writer = csv.DictWriter(cf, fieldnames=keys)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        with open(md_path, 'w') as mf:
            mf.write('| ' + ' | '.join(keys) + ' |\n')
            mf.write('|' + '---|' * len(keys) + '\n')
            for r in rows:
                mf.write('| ' + ' | '.join(str(r.get(k, '')) for k in keys) + ' |\n')
    else:
        open(csv_path, 'w').close()
        open(md_path, 'w').write('No results found.\n')
    return csv_path, md_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Stage-2: Collect results to CSV/MD from manifest or directory')
    p.add_argument('--manifest', type=str, default='', help='Path to manifest.csv produced by Stage-1')
    p.add_argument('--prefix', type=str, default='', help='Directory to scan for results/final_metrics.txt')
    p.add_argument('--out_dir', type=str, default='out/sweeps', help='Output directory for summary files')
    p.add_argument('--tag', type=str, default='sweep', help='Tag for output filenames')
    return p.parse_args()


def main():
    args = parse_args()
    if args.manifest and os.path.isfile(args.manifest):
        rows = collect_from_manifest(args.manifest)
    elif args.prefix and os.path.isdir(args.prefix):
        rows = collect_from_dir(args.prefix)
    else:
        raise SystemExit('Provide --manifest or --prefix')
    csv_path, md_path = write_summary(rows, args.out_dir, args.tag)
    print(f'[I] Summary written:\n  CSV: {csv_path}\n  MD : {md_path}')


if __name__ == '__main__':
    main()


