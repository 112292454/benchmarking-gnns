#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import datetime as dt
import os
import re
import shlex
import subprocess
import sys
import queue
import signal
import threading
from typing import Dict, List, Optional, Tuple

HARD_HOST_WEIGHTS: Dict[str, Dict[str, int]] = {
    # 固定权重：cpu 与 gpu 能力评分（由需求指定）
    "2080": {"cpu": 1, "gpu": 3},
    "3090": {"cpu": 3, "gpu": 8},
    "4090": {"cpu": 3, "gpu": 6},
    "a800": {"cpu": 5, "gpu": 3},
}

# registry of running subprocesses for graceful shutdown
RUN_PROCS: List[subprocess.Popen] = []
STOP_EVENT = threading.Event()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto sweep runner for molecules regression with labeled ratio support and post-run analysis"
    )
    parser.add_argument("--config", required=False, help="Path to base config JSON for the main script")
    parser.add_argument("--config_template", required=False,
                        help="Optional: Template path with {MODEL} placeholder, e.g. /.../molecules_graph_regression_{MODEL}_ZINC_100k.json")
    parser.add_argument("--dataset", default="ZINC", help="Dataset name (e.g., ZINC)")
    parser.add_argument("--model", default="GatedGCN", help="Model name (e.g., GatedGCN)")
    parser.add_argument("--models", type=str, default="",
                        help="Space-separated model list to sweep, e.g. 'GCN GIN GAT GraphSage GatedGCN'")
    parser.add_argument("--gpu_id", default="0", help="GPU id to use")
    parser.add_argument(
        "--out_dir",
        default="out/sweeps",
        help="Base output directory (per-run subdirs will be created under this)",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.1 1.0",
        help="Space-separated labeled ratios, e.g. '0.05 0.1 0.2 1.0'",
    )
    parser.add_argument(
        "--seeds", type=str, default="0", help="Space-separated seeds, e.g. '0 1 2'"
    )
    parser.add_argument(
        "--max_parallel", type=int, default=2, help="Max concurrent runs"
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="Space-separated GPU ids to use, e.g. '0 1 2 3'",
    )
    parser.add_argument(
        "--gpu_slots",
        type=int,
        default=1,
        help="How many concurrent jobs allowed per single GPU (default 1)",
    )
    parser.add_argument(
        "--hosts",
        type=str,
        default="",
        help="Space-separated hostnames for SSH (e.g., '2080 3090 4090 a800'). Empty means local-only",
    )
    parser.add_argument(
        "--host_gpus",
        type=str,
        default="",
        help=(
            "Optional host->gpus map. Format: '2080:0,1 3090:0,1,2,3 4090:0,1 a800:0,1,2,3,4,5,6,7'. "
            "If omitted, --gpus will be used for all hosts"
        ),
    )
    parser.add_argument(
        "--python",
        type=str,
        default="",
        help="Optional python binary path to use on remote hosts. Defaults to current sys.executable",
    )
    parser.add_argument(
        "--schedule_by",
        choices=["cpu", "gpu"],
        default="cpu",
        help="Host capacity criterion for distributing slots (default cpu)",
    )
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
    if not ns.config and not ns.config_template:
        parser.error("Either --config or --config_template must be provided")
    return ns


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
        "--config", shlex.quote(config),
        "--dataset", shlex.quote(dataset),
        "--model", shlex.quote(model),
        "--gpu_id", shlex.quote(str(gpu_id)),
        "--out_dir", shlex.quote(out_dir if out_dir.endswith("/") else out_dir + "/"),
        "--labeled_ratio", shlex.quote(f"{ratio}"),
        "--label_split_seed", shlex.quote(str(seed)),
    ]
    if stop_mode == "epochs":
        parts += ["--epochs", shlex.quote(str(epochs))]
    if label_indices_path:
        parts += ["--label_indices_path", shlex.quote(label_indices_path)]
    if extra_args.strip():
        parts += shlex.split(extra_args)
    return " ".join(parts)


def model_alias_to_base_and_extra(token: str) -> Tuple[str, str]:
    """Map model aliases to (base_model, extra_cli_args).
    Example: 'gatedgcn-e-pe' => ("GatedGCN", "--pos_enc True --pos_enc_dim 16 --edge_feat True")
    """
    t = token.strip()
    norm = t.lower().replace("_", "-")
    if norm in ("gatedgcn-e-pe", "gatedgcn-pe", "gatedgcn-epe"):
        return "GatedGCN", "--pos_enc True --pos_enc_dim 16 --edge_feat True"
    return token, ""

def launch_and_wait(cmd: str, log_path: str) -> int:
    ensure_dir(os.path.dirname(log_path))
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        RUN_PROCS.append(proc)
        try:
            return_code = proc.wait()
        finally:
            # 进程退出后，从注册表移除
            try:
                RUN_PROCS.remove(proc)
            except ValueError:
                pass
    return return_code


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


def summarize_to_csv_md(
    rows: List[Dict[str, str]], base_out_dir: str, tag: str
) -> Tuple[str, str]:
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


def main():
    args = parse_args()

    py = args.python if args.python else sys.executable
    main_py = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "main_molecules_graph_regression.py"))

    ratios = [float(x) for x in args.ratios.split()] if args.ratios.strip() else [1.0]
    seeds = [int(x) for x in args.seeds.split()] if args.seeds.strip() else [0]
    models = [m for m in args.models.split()] if args.models.strip() else [args.model]

    base_out = args.out_dir
    ensure_dir(base_out)

    jobs: List[Tuple[str, str, str, float, int, str, str, str, str]] = []
    # tuple: (job_id, job_out_dir, log_file, ratio, seed, stop_mode, display_model, base_model, extra_cli)
    now_tag = dt.datetime.now().strftime('%H%M%S')
    for model in models:
        for r in ratios:
            for s in seeds:
                job_id = f"{model}_{args.dataset}_ratio{r:.3f}_seed{s}_{now_tag}"
                job_out_dir = os.path.join(base_out, job_id)
                log_file = os.path.join(job_out_dir, "run.log")
                base_model, extra_cli = model_alias_to_base_and_extra(model)
                jobs.append((job_id, job_out_dir, log_file, r, s, args.stop_mode, model, base_model, extra_cli))

    print(f"[I] Prepared {len(jobs)} jobs. Launching up to {args.max_parallel} in parallel...")

    results: List[Dict[str, str]] = []

    # Build execution slots across hosts and GPUs (deduped, constraint-aware)
    # Each slot is a tuple (host_or_empty, gpu_id)
    slots: List[Tuple[str, str]] = []
    hosts = [h for h in args.hosts.split()] if args.hosts.strip() else [""]
    host_to_gpus: Dict[str, List[str]] = {}

    # Parse host->gpus mapping
    if args.host_gpus.strip():
        mappings: Dict[str, List[str]] = {}
        for token in args.host_gpus.split():
            if ":" in token:
                host, g = token.split(":", 1)
                mappings[host] = g.split(",") if g else []
        for h in hosts:
            host_to_gpus[h] = mappings.get(h, [g for g in args.gpus.split()] if args.gpus.strip() else [str(args.gpu_id)])
    else:
        base_gpus = [g for g in args.gpus.split()] if args.gpus.strip() else [str(args.gpu_id)]
        for h in hosts:
            host_to_gpus[h] = base_gpus

    # Step 1: base slots = one per GPU
    per_gpu_count: Dict[Tuple[str, str], int] = {}
    for h in hosts:
        for gid in host_to_gpus.get(h, [str(args.gpu_id)]):
            slots.append((h, gid))
            per_gpu_count[(h, gid)] = 1

    # Step 2: enforce at least 2 slots per host if capacity allows (respect gpu_slots per GPU)
    for h in hosts:
        gpus = host_to_gpus.get(h, [str(args.gpu_id)])
        host_capacity = max(1, len(gpus) * max(1, args.gpu_slots))
        # Current slots for host
        current = sum(1 for (hh, _) in slots if hh == h)
        target = min(host_capacity, 2)
        i = 0
        while current < target:
            gid = gpus[i % len(gpus)]
            if per_gpu_count.get((h, gid), 0) < max(1, args.gpu_slots):
                slots.append((h, gid))
                per_gpu_count[(h, gid)] = per_gpu_count.get((h, gid), 0) + 1
                current += 1
            i += 1

    # Step 3: compute required parallelism thresholds
    min_host_slots = 2 * len(hosts)
    total_gpus = sum(len(host_to_gpus.get(h, [str(args.gpu_id)])) for h in hosts)
    min_required_slots = max(min_host_slots, total_gpus)
    # 并发度仅上调到满足最小需求，不因权重无限扩张
    effective_max_parallel = max(args.max_parallel, min_required_slots)

    slot_queue: "queue.Queue[Tuple[str,str]]" = queue.Queue()
    for s in slots:
        slot_queue.put(s)

    def _run_and_collect(job):
        job_id, job_out_dir, log_file, ratio, seed, stop_mode, display_model, base_model, extra_cli = job
        ensure_dir(job_out_dir)
        # pick config
        if args.config_template:
            config_path = args.config_template.format(MODEL=base_model)
        else:
            config_path = args.config
        # acquire a slot (host, gpu)
        host, gpu_id = slot_queue.get()
        # compose a unique remote log and pid file under job_out_dir for remote cleanup fallback
        remote_log = os.path.join(job_out_dir, "remote.log")
        remote_pid = os.path.join(job_out_dir, "remote.pid")
        merged_extra = (args.extra_args + " " + extra_cli).strip()
        cmd = build_cmd(
            py=py,
            main_py=main_py,
            config=config_path,
            dataset=args.dataset,
            model=base_model,
            gpu_id=gpu_id,
            out_dir=job_out_dir,
            ratio=ratio,
            seed=seed,
            stop_mode=stop_mode,
            epochs=args.epochs,
            label_indices_path=args.label_indices_path,
            extra_args=merged_extra,
        )
        # wrap with ssh if host specified
        if host:
            # write remote pid file to allow manual cleanup if needed
            remote_cmd = (
                f"cd {shlex.quote(os.path.dirname(main_py))} && "
                f"bash -lc 'echo $$ > {shlex.quote(remote_pid)}; {cmd} 2>&1 | tee {shlex.quote(remote_log)}'"
            )
            full_cmd = f"ssh {shlex.quote(host)} {shlex.quote(remote_cmd)}"
            print(f"[RUN] {job_id} model={display_model} base={base_model} ({host} GPU {gpu_id})\n  -> {full_cmd}")
            try:
                rc = launch_and_wait(full_cmd, log_file)
            finally:
                slot_queue.put((host, gpu_id))
        else:
            print(f"[RUN] {job_id} model={display_model} base={base_model} (GPU {gpu_id})\n  -> {cmd}")
            try:
                rc = launch_and_wait(cmd, log_file)
            finally:
                slot_queue.put((host, gpu_id))

        # parse final metrics
        metrics_path = os.path.join(job_out_dir, "results", "final_metrics.txt")
        metrics = parse_final_metrics(metrics_path)
        row: Dict[str, str] = {
            "job_id": job_id,
            "model": display_model,
            "ratio": f"{ratio:.3f}",
            "seed": str(seed),
            "return_code": str(rc),
        }
        if metrics:
            for k, v in metrics.items():
                row[k] = f"{v:.6f}"
        else:
            row["error"] = "metrics_not_found"
        return row

    def _terminate_all_procs():
        # 终止本机已启动的 ssh/python 子进程（远端进程通常随 ssh 退出）
        for p in list(RUN_PROCS):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass

    # 动态 worker 调度：为每个 slot 启动一个 worker 线程，循环从 job 队列取任务
    jobs_queue: "queue.Queue[Tuple[str, str, str, float, int, str, str, str, str]]" = queue.Queue()
    for j in jobs:
        jobs_queue.put(j)

    results_lock = threading.Lock()

    def run_worker(worker_id: int, slot_host: str, slot_gpu: str):
        print(f"[WORKER] start id={worker_id} host={'local' if not slot_host else slot_host} gpu={slot_gpu}")
        while not STOP_EVENT.is_set():
            try:
                job = jobs_queue.get_nowait()
            except queue.Empty:
                break
            try:
                # override slot_queue: run on fixed slot
                job_id, job_out_dir, log_file, ratio, seed, stop_mode, display_model, base_model, extra_cli = job
                ensure_dir(job_out_dir)
                print(f"[ASSIGN] worker={worker_id} -> job={job_id} model={display_model} base={base_model} host={'local' if not slot_host else slot_host} gpu={slot_gpu}")
                if args.config_template:
                    config_path = args.config_template.format(MODEL=base_model)
                else:
                    config_path = args.config
                remote_log = os.path.join(job_out_dir, "remote.log")
                remote_pid = os.path.join(job_out_dir, "remote.pid")
                merged_extra = (args.extra_args + " " + extra_cli).strip()
                cmd = build_cmd(
                    py=py,
                    main_py=main_py,
                    config=config_path,
                    dataset=args.dataset,
                    model=base_model,
                    gpu_id=slot_gpu,
                    out_dir=job_out_dir,
                    ratio=ratio,
                    seed=seed,
                    stop_mode=stop_mode,
                    epochs=args.epochs,
                    label_indices_path=args.label_indices_path,
                    extra_args=merged_extra,
                )
                if slot_host:
                    remote_cmd = (
                        f"cd {shlex.quote(os.path.dirname(main_py))} && "
                        f"bash -lc 'echo $$ > {shlex.quote(remote_pid)}; {cmd} 2>&1 | tee {shlex.quote(remote_log)}'"
                    )
                    full_cmd = f"ssh {shlex.quote(slot_host)} {shlex.quote(remote_cmd)}"
                    print(f"[RUN] {job_id} model={display_model} base={base_model} ({slot_host} GPU {slot_gpu})\n  -> {full_cmd}")
                    rc = launch_and_wait(full_cmd, log_file)
                else:
                    print(f"[RUN] {job_id} model={display_model} base={base_model} (GPU {slot_gpu})\n  -> {cmd}")
                    rc = launch_and_wait(cmd, log_file)
                # collect
                metrics_path = os.path.join(job_out_dir, "results", "final_metrics.txt")
                metrics = parse_final_metrics(metrics_path)
                row: Dict[str, str] = {
                    "job_id": job_id,
                    "model": display_model,
                    "ratio": f"{ratio:.3f}",
                    "seed": str(seed),
                    "return_code": str(rc),
                }
                if metrics:
                    for k, v in metrics.items():
                        row[k] = f"{v:.6f}"
                with results_lock:
                    results.append(row)
                print(f"[DONE] {row['job_id']} -> return_code={row['return_code']}")
            except KeyboardInterrupt:
                STOP_EVENT.set()
                break
            except Exception as e:
                print(f"[ERR ] job crashed: {e}")
            finally:
                jobs_queue.task_done()

    workers: List[threading.Thread] = []
    # 限制 worker 数为有效并行度与槽数的较小值
    num_workers = min(effective_max_parallel, len(slots))
    print(f"[SLOTS] total_slots={len(slots)} min_required_parallel={min_required_slots} effective_parallel={effective_max_parallel} actual_workers={num_workers}")
    # 展示即将启用的前 num_workers 槽明细
    for i in range(num_workers):
        sh, sg = slots[i]
        print(f"[SLOT/{i}] host={'local' if not sh else sh} gpu={sg}")
    # 启动前 num_workers 个固定槽作为 worker
    for i in range(num_workers):
        slot_host, slot_gpu = slots[i]
        t = threading.Thread(target=run_worker, args=(i, slot_host, slot_gpu), daemon=True)
        t.start()
        workers.append(t)

    try:
        for t in workers:
            t.join()
    except KeyboardInterrupt:
        print("\n[W] Caught KeyboardInterrupt. Terminating all running jobs...")
        STOP_EVENT.set()
        _terminate_all_procs()
        # best-effort wait
        for t in workers:
            t.join(timeout=1.0)

    # sort by ratio, seed
    def _key(r: Dict[str, str]):
        try:
            return (float(r.get("ratio", 0)), int(r.get("seed", 0)))
        except Exception:
            return (0.0, 0)

    results.sort(key=_key)
    tag_models = ("-".join(models))[:60]
    csv_path, md_path = summarize_to_csv_md(results, base_out, tag=f"{tag_models}_{args.dataset}")
    print(f"[I] Wrote summary:\n  CSV: {csv_path}\n  MD : {md_path}")

    # brief console summary
    for r in results:
        desc = (
            f"model={r.get('model')} ratio={r.get('ratio')} seed={r.get('seed')} "
            f"Test_MAE={r.get('Test MAE','-')} Val_MAE={r.get('Best Val MAE','-')} "
            f"Test_R2={r.get('Test R²','-')} Time(s)={r.get('Total Training Time','-')}"
        )
        print("  - " + desc)

    # Aggregate means over seeds per (model, ratio)
    def _to_float(x: Optional[str]) -> Optional[float]:
        try:
            return float(x) if x is not None else None
        except Exception:
            return None

    groups: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for r in results:
        key = (r.get("model", ""), r.get("ratio", ""))
        groups.setdefault(key, []).append(r)

    mean_rows: List[Dict[str, str]] = []
    keys_num = ["Test MAE", "Train MAE", "Test R²", "Train R²", "Best Val MAE", "Total Training Time"]
    for (model, ratio), items in groups.items():
        agg: Dict[str, float] = {k: 0.0 for k in keys_num}
        counts: Dict[str, int] = {k: 0 for k in keys_num}
        for it in items:
            for k in keys_num:
                v = _to_float(it.get(k))
                if v is not None:
                    agg[k] += v
                    counts[k] += 1
        row = {
            "model": model,
            "ratio": ratio,
            "seeds": str(len(items)),
        }
        for k in keys_num:
            if counts[k] > 0:
                row[f"mean_{k}"] = f"{agg[k]/counts[k]:.6f}"
        mean_rows.append(row)

    mean_csv, mean_md = summarize_to_csv_md(mean_rows, base_out, tag=f"means_{tag_models}_{args.dataset}")
    print(f"[I] Wrote mean summary:\n  CSV: {mean_csv}\n  MD : {mean_md}")


if __name__ == "__main__":
    main()


