#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import shlex
import sys
from typing import Dict, List, Optional, Tuple


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_cmd(
    py: str,
    main_py: str,
    config: str,
    dataset: str,
    model: str,
    gpu_id: str,
    out_dir: str,
    ratio: float,
    seed: int,
    stop_mode: str,
    epochs: int,
    label_indices_path: Optional[str],
    extra_args: str,
) -> str:
    parts: List[str] = [
        shlex.quote(py),
        shlex.quote(main_py),
        "--config",
        shlex.quote(config),
        "--dataset",
        shlex.quote(dataset),
        "--model",
        shlex.quote(model),
        "--gpu_id",
        shlex.quote(str(gpu_id)),
        "--out_dir",
        shlex.quote(out_dir if out_dir.endswith("/") else out_dir + "/"),
    ]
    # Only append labeled subset flags for regression main
    is_classification = "superpixels" in os.path.basename(main_py)
    if not is_classification:
        parts += [
            "--labeled_ratio",
            shlex.quote(f"{ratio}"),
            "--label_split_seed",
            shlex.quote(str(seed)),
        ]
    if stop_mode == "epochs":
        parts += ["--epochs", shlex.quote(str(epochs))]
    if label_indices_path:
        parts += ["--label_indices_path", shlex.quote(label_indices_path)]
    if extra_args.strip():
        parts += shlex.split(extra_args)
    return " ".join(parts)


def model_alias_to_base_and_extra(token: str) -> Tuple[str, str]:
    t = token.strip()
    norm = t.lower().replace("_", "-")
    if norm in ("gatedgcn-e-pe", "gatedgcn-pe", "gatedgcn-epe"):
        return "GatedGCN", "--pos_enc True --pos_enc_dim 16 --edge_feat True"
    return token, ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-1: Generate commands.txt and manifest.csv for Slurm submission (no execution)."
    )
    parser.add_argument("--main", type=str, default="",
                        help="Main entry script path. Defaults to molecules regression main if empty.")
    # Legacy single-run options (still supported)
    parser.add_argument("--config", required=False, help="Path to base config JSON for the main script")
    parser.add_argument("--config_template", required=False,
                        help="Template path with {MODEL} placeholder (legacy single dataset mode)")
    parser.add_argument("--dataset", default="ZINC", help="Dataset name (legacy single dataset mode)")
    parser.add_argument("--model", default="GatedGCN", help="Model name (legacy single dataset mode)")
    parser.add_argument("--models", type=str, default="",
                        help="Space-separated model list to sweep, e.g. 'GCN GIN GAT GraphSage GatedGCN'")
    # New multi-task options
    parser.add_argument("--include_cls", action="store_true",
                        help="Include classification task generation")
    parser.add_argument("--include_reg", action="store_true",
                        help="Include regression task generation")
    parser.add_argument("--datasets_cls", type=str, default="PROTEINS,Mutagenicity,COIL-DEL,DBLP_v1,DD,TWITTER-Real-Graph-Partial,SYNTHETIC,COLORS-3",
                        help="Comma-separated classification datasets")
    parser.add_argument("--datasets_reg", type=str, default="ZINC,AQSOL,QM9_GNN",
                        help="Comma-separated regression datasets")
    parser.add_argument("--config_template_cls", type=str, default="configs/superpixels_graph_classification_{MODEL}_MNIST_{SCALE}.json",
                        help="Classification config template with {MODEL} and {SCALE}")
    parser.add_argument("--config_template_reg", type=str, default="configs/molecules_graph_regression_{MODEL}_ZINC_{SCALE}.json",
                        help="Regression config template with {MODEL} and {SCALE}")
    parser.add_argument("--scales", type=str, default="100k",
                        help="Space-separated scales to tag configs, e.g. '100k 500k'")
    parser.add_argument("--python", type=str, default="python", help="Python binary to use (default: 'python')")
    parser.add_argument("--out_dir", default="out/sweeps", help="Base output directory (sweep_dir will be inside)")
    parser.add_argument(
        "--sweep_dir",
        type=str,
        default="",
        help="Optional explicit sweep directory. If not provided, will be created as out_dir/sweep_{DATASET}_{timestamp}",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.1 1.0",
        help="Space-separated labeled ratios, e.g. '0.05 0.1 0.2 1.0'",
    )
    parser.add_argument("--seeds", type=str, default="0", help="Space-separated seeds, e.g. '0 1 2'")
    parser.add_argument(
        "--stop_mode",
        choices=["epochs", "lr"],
        default="epochs",
        help="epochs: fixed epochs; lr: rely on LR scheduler early-stop (do not pass --epochs)",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Epochs for stop_mode=epochs")
    parser.add_argument(
        "--label_indices_path",
        type=str,
        default=None,
        help="Optional path to JSON file with precomputed labeled indices",
    )
    parser.add_argument(
        "--extra_args",
        type=str,
        default="",
        help="Extra CLI string appended to each run (advanced)",
    )
    ns = parser.parse_args()
    # Validation: legacy single-dataset mode requires config/template
    # New multi-mode (include_cls/reg) can omit legacy config args because it uses *_template_* params
    if not (ns.include_cls or ns.include_reg):
        if not ns.config and not ns.config_template:
            parser.error("Either --config or --config_template must be provided")
    return ns


def summarize_readme(sweep_dir: str, manifest_csv: str, commands_txt: str) -> None:
    readme_path = os.path.join(sweep_dir, "README.sweep.txt")
    with open(readme_path, "w") as f:
        f.write(
            "This directory was generated by generate_slurm_sweep.py (Stage-1).\n\n"
        )
        f.write(f"Manifest: {manifest_csv}\n")
        f.write(f"Commands: {commands_txt}\n\n")
        f.write(
            "Typical usage:\n"
            "  # Submit with your own Slurm wrapper (example)\n"
            "  # while read -r CMD; do sbatch run_single.sh \"$CMD\"; done < commands.txt\n"
        )


def main():
    args = parse_args()
    # Always prefer generic 'python' unless user overrides
    py = args.python if args.python else "python"
    if args.main and args.main.strip():
        main_py = args.main
    else:
        main_py = "main_molecules_graph_regression.py"

    ratios = [float(x) for x in args.ratios.split()] if args.ratios.strip() else [1.0]
    seeds = [int(x) for x in args.seeds.split()] if args.seeds.strip() else [0]
    models = [m for m in args.models.split()] if args.models.strip() else [args.model]
    scales = [s for s in args.scales.split()] if args.scales.strip() else ["100k", "500k"]
    ds_cls = [d.strip() for d in args.datasets_cls.split(",") if d.strip()]
    ds_reg = [d.strip() for d in args.datasets_reg.split(",") if d.strip()]

    ensure_dir(args.out_dir)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_key = "ALL"
    sweep_dir = args.sweep_dir if (args.sweep_dir and args.sweep_dir.strip()) else os.path.join(args.out_dir, f"sweep_{sweep_key}_{ts}")
    ensure_dir(sweep_dir)

    commands_path = os.path.join(sweep_dir, "commands.txt")
    manifest_path = os.path.join(sweep_dir, "manifest.csv")

    now_tag = dt.datetime.now().strftime("%H%M%S")
    jobs: List[Tuple[str, str, str, float, int, str, str, str, str]] = []
    # Build jobs across classification
    if args.include_cls:
        main_cls = "main_superpixels_graph_classification.py"
        for ds in ds_cls:
            for model in models:
                base_model, extra_cli = model_alias_to_base_and_extra(model)
                for scale in scales:
                    config_path = args.config_template_cls.format(MODEL=base_model, SCALE=scale)
                    if not os.path.isfile(config_path):
                        continue
                    for s in seeds:
                        r = 1.0  # classification ignores labeled_ratio
                        jid = f"{base_model}_{ds}_{scale}_seed{s}_{now_tag}"
                        jout = os.path.join(sweep_dir, jid)
                        ensure_dir(jout)
                        # build cmd for classification main
                        cmd = build_cmd(py=py, main_py=main_cls, config=config_path, dataset=ds, model=base_model,
                                        gpu_id="0", out_dir=jout, ratio=r, seed=s, stop_mode=args.stop_mode,
                                        epochs=args.epochs, label_indices_path=args.label_indices_path, extra_args=extra_cli)
                        jobs.append((jid, jout, config_path, r, s, args.stop_mode, model, base_model, extra_cli))
                        open(os.path.join(jout, "_cmd.txt"), "w").write(cmd + "\n")

    # Build jobs across regression
    if args.include_reg:
        main_reg = "main_molecules_graph_regression.py"
        for ds in ds_reg:
            for model in models:
                base_model, extra_cli0 = model_alias_to_base_and_extra(model)
                # add qm9 property if needed
                extra_cli = (extra_cli0 + (" --target_property homo" if ds == "QM9_GNN" else "")).strip()
                for scale in scales:
                    config_path = args.config_template_reg.format(MODEL=base_model, SCALE=scale)
                    if not os.path.isfile(config_path):
                        continue
                    for r in ratios:
                        for s in seeds:
                            jid = f"{base_model}_{ds}_{scale}_ratio{r:.3f}_seed{s}_{now_tag}"
                            jout = os.path.join(sweep_dir, jid)
                            ensure_dir(jout)
                            cmd = build_cmd(py=py, main_py=main_reg, config=config_path, dataset=ds, model=base_model,
                                            gpu_id="0", out_dir=jout, ratio=r, seed=s, stop_mode=args.stop_mode,
                                            epochs=args.epochs, label_indices_path=args.label_indices_path, extra_args=extra_cli)
                            jobs.append((jid, jout, config_path, r, s, args.stop_mode, model, base_model, extra_cli))
                            open(os.path.join(jout, "_cmd.txt"), "w").write(cmd + "\n")

    # write commands and manifest
    with open(commands_path, "w") as cf, open(manifest_path, "w", newline="") as mf:
        fieldnames = [
            "job_id",
            "dataset",
            "model",
            "base_model",
            "ratio",
            "seed",
            "out_dir",
            "config",
            "main",
            "cmd",
        ]
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()
        for job in jobs:
            (job_id, job_out_dir, config_path, ratio, seed, stop_mode, display_model, base_model, extra_cli) = job
            # infer dataset and main from job_id hints or cmd file
            # read prebuilt cmd from _cmd.txt for manifest
            cmd = open(os.path.join(job_out_dir, "_cmd.txt"), "r").read().strip()
            # extract dataset token from job_id (after model_ and before _scale)
            try:
                ds_token = job_id.split("_", 2)[1]
            except Exception:
                ds_token = ""
            cf.write(cmd + "\n")
            writer.writerow(
                {
                    "job_id": job_id,
                    "dataset": ds_token,
                    "model": display_model,
                    "base_model": base_model,
                    "ratio": f"{ratio:.3f}",
                    "seed": str(seed),
                    "out_dir": job_out_dir,
                    "config": config_path,
                    "main": cmd.split()[1],
                    "cmd": cmd,
                }
            )

    summarize_readme(sweep_dir, manifest_path, commands_path)
    print(f"[I] Prepared {len(jobs)} jobs under: {sweep_dir}")
    print(f"[I] Wrote commands: {commands_path}")
    print(f"[I] Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()


