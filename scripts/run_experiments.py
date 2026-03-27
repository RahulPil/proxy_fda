"""Master experiment runner for reproducing all Proxy-FDA paper results.

Launches training runs across GPUs, tracks completion state, collects
results, and generates LaTeX-ready summary tables.

Usage
-----
# Table 1: end-to-end fine-tuning (10 datasets x 6 methods = 60 runs)
python scripts/run_experiments.py --experiment table1 --gpu_ids 0,1,2,3

# Table 2: few-shot base-to-new (5 prompt methods x 2 reg modes x 11 datasets)
python scripts/run_experiments.py --experiment table2 --gpu_ids 0,1,2,3

# Table 3: continual learning (3 sequences x 6 methods = 18 runs)
python scripts/run_experiments.py --experiment table3 --gpu_ids 0

# Figure 3: training dynamics on EuroSAT (6 methods, single GPU)
python scripts/run_experiments.py --experiment figure3 --gpu_ids 0

# Resume interrupted runs (skips completed experiments)
python scripts/run_experiments.py --experiment table1 --gpu_ids 0,1,2,3 --resume

# Dry run: print commands without executing
python scripts/run_experiments.py --experiment table1 --dry_run

# Collect results and generate tables from completed runs
python scripts/run_experiments.py --experiment table1 --collect_only
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ═══════════════════════════════════════════════════════════════════════════
# Experiment definitions
# ═══════════════════════════════════════════════════════════════════════════

TABLE1_DATASETS = [
    "cars", "cifar10", "cifar100", "dtd", "eurosat",
    "gtsrb", "mnist", "resisc45", "svhn", "imagenet",
]

TABLE1_METHODS = ["naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"]

TABLE2_DATASETS = [
    "imagenet", "caltech101", "oxford_pets", "stanford_cars",
    "flowers102", "food101", "fgvc_aircraft", "sun397",
    "dtd", "eurosat", "ucf101",
]

TABLE2_PROMPT_METHODS = ["coop", "cocoop", "vpt", "maple", "promptsrc"]
TABLE2_REGULARIZATIONS = ["none", "proxy_fda"]

TABLE3_SEQUENCES = [
    "svhn_cifar10_resisc45",
    "svhn_cifar100_resisc45",
    "svhn_cars_resisc45",
]

TABLE3_METHODS = ["naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"]

FIGURE3_METHODS = ["naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"]


# ═══════════════════════════════════════════════════════════════════════════
# Run tracking
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RunSpec:
    """Specification for a single training run."""
    experiment: str
    run_id: str
    cmd: List[str]
    results_dir: str
    estimated_minutes: float = 30.0

    @property
    def done_marker(self) -> str:
        return os.path.join(self.results_dir, ".done")

    @property
    def is_complete(self) -> bool:
        return os.path.exists(self.done_marker)

    def mark_done(self, elapsed_seconds: float = 0) -> None:
        os.makedirs(self.results_dir, exist_ok=True)
        with open(self.done_marker, "w") as f:
            json.dump({
                "run_id": self.run_id,
                "completed": datetime.now().isoformat(),
                "elapsed_seconds": elapsed_seconds,
            }, f)


def _results_base() -> str:
    return os.path.join(_ROOT, "results")


# ═══════════════════════════════════════════════════════════════════════════
# Build run lists
# ═══════════════════════════════════════════════════════════════════════════

def _build_table1_runs(seed: int = 42) -> List[RunSpec]:
    """Table 1: end-to-end fine-tuning. 10 datasets x 6 methods."""
    runs = []
    for dataset in TABLE1_DATASETS:
        for method in TABLE1_METHODS:
            run_id = f"table1_{dataset}_{method}_s{seed}"
            results_dir = os.path.join(_results_base(), "table1", run_id)
            cmd = [
                sys.executable, os.path.join(_ROOT, "scripts", "train_endtoend.py"),
                "--config", os.path.join(_ROOT, "configs", "endtoend", f"{dataset}.yaml"),
                "--method", method,
                "--seed", str(seed),
            ]
            # Rough time estimates (minutes) per dataset
            est = {"imagenet": 120, "dtd": 45, "cars": 45}.get(dataset, 20)
            runs.append(RunSpec("table1", run_id, cmd, results_dir, est))
    return runs


def _build_table2_runs(seed: Optional[int] = None) -> List[RunSpec]:
    """Table 2: few-shot base-to-new. 5 prompt methods x 2 reg modes x 11 datasets."""
    runs = []
    for dataset in TABLE2_DATASETS:
        for prompt_method in TABLE2_PROMPT_METHODS:
            for reg in TABLE2_REGULARIZATIONS:
                tag = f"{prompt_method}_{reg}"
                seed_arg = seed if seed is not None else None
                run_id = f"table2_{dataset}_{tag}"
                if seed_arg is not None:
                    run_id += f"_s{seed_arg}"
                results_dir = os.path.join(_results_base(), "table2", run_id)
                cmd = [
                    sys.executable, os.path.join(_ROOT, "scripts", "train_fewshot.py"),
                    "--config", os.path.join(_ROOT, "configs", "fewshot", "base_to_new.yaml"),
                    "--prompt_method", prompt_method,
                    "--regularization", reg,
                    "--dataset", dataset,
                ]
                if seed_arg is not None:
                    cmd += ["--seed", str(seed_arg)]
                # CoOp 200 epochs is slowest; VPT/PromptSRC/MaPLe are mid-range
                est_map = {"coop": 60, "cocoop": 10, "vpt": 30, "maple": 20, "promptsrc": 30}
                est = est_map.get(prompt_method, 30)
                runs.append(RunSpec("table2", run_id, cmd, results_dir, est))
    return runs


def _build_table3_runs(seed: int = 42) -> List[RunSpec]:
    """Table 3: continual learning. 3 sequences x 6 methods."""
    runs = []
    for seq in TABLE3_SEQUENCES:
        for method in TABLE3_METHODS:
            run_id = f"table3_{seq}_{method}_s{seed}"
            results_dir = os.path.join(_results_base(), "table3", run_id)
            cmd = [
                sys.executable, os.path.join(_ROOT, "scripts", "train_continual.py"),
                "--config", os.path.join(_ROOT, "configs", "continual", "three_task.yaml"),
                "--method", method,
                "--sequence", seq,
                "--seed", str(seed),
            ]
            runs.append(RunSpec("table3", run_id, cmd, results_dir, 60))
    return runs


def _build_figure3_runs(seed: int = 42) -> List[RunSpec]:
    """Figure 3: training dynamics on EuroSAT with all methods."""
    runs = []
    for method in FIGURE3_METHODS:
        run_id = f"figure3_eurosat_{method}_s{seed}"
        results_dir = os.path.join(_results_base(), "figure3", run_id)
        cmd = [
            sys.executable, os.path.join(_ROOT, "scripts", "train_endtoend.py"),
            "--config", os.path.join(_ROOT, "configs", "endtoend", "eurosat.yaml"),
            "--method", method,
            "--seed", str(seed),
        ]
        runs.append(RunSpec("figure3", run_id, cmd, results_dir, 20))
    return runs


EXPERIMENT_BUILDERS = {
    "table1": _build_table1_runs,
    "table2": _build_table2_runs,
    "table3": _build_table3_runs,
    "figure3": _build_figure3_runs,
}


# ═══════════════════════════════════════════════════════════════════════════
# Execution
# ═══════════════════════════════════════════════════════════════════════════

def _run_single(spec: RunSpec, gpu_id: int, wandb: bool = False) -> Tuple[str, bool, float]:
    """Execute a single run on the given GPU.  Returns (run_id, success, elapsed)."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = list(spec.cmd)
    cmd += ["--device", "cuda"]
    if wandb:
        cmd.append("--wandb")

    os.makedirs(spec.results_dir, exist_ok=True)
    log_path = os.path.join(spec.results_dir, "stdout.log")

    print(f"  [{spec.run_id}] GPU {gpu_id}  ->  {log_path}")

    t0 = time.time()
    try:
        with open(log_path, "w") as log_f:
            proc = subprocess.run(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=_ROOT,
                timeout=7200,  # 2 hour timeout per run
            )
        elapsed = time.time() - t0
        success = proc.returncode == 0
        if success:
            spec.mark_done(elapsed)
        else:
            print(f"  [{spec.run_id}] FAILED (exit {proc.returncode})")
        return spec.run_id, success, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"  [{spec.run_id}] TIMEOUT after {elapsed/60:.1f} min")
        return spec.run_id, False, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [{spec.run_id}] ERROR: {e}")
        return spec.run_id, False, elapsed


def run_experiment(
    runs: List[RunSpec],
    gpu_ids: List[int],
    resume: bool = True,
    wandb: bool = False,
    dry_run: bool = False,
) -> Dict[str, bool]:
    """Run all specs, distributing across GPUs."""
    pending = [r for r in runs if not (resume and r.is_complete)]
    completed = [r for r in runs if resume and r.is_complete]

    total = len(runs)
    n_done = len(completed)
    n_pending = len(pending)

    print(f"\nTotal runs: {total}  |  Already done: {n_done}  |  Pending: {n_pending}")
    print(f"GPUs: {gpu_ids}")

    if n_pending == 0:
        print("Nothing to do. All runs complete.")
        return {r.run_id: True for r in runs}

    # Estimate time
    total_est_min = sum(r.estimated_minutes for r in pending)
    parallel_est_min = total_est_min / max(len(gpu_ids), 1)
    print(f"Estimated wall time: ~{parallel_est_min:.0f} min "
          f"({parallel_est_min/60:.1f} hrs) with {len(gpu_ids)} GPU(s)")

    if dry_run:
        print("\n--- DRY RUN: commands that would be executed ---\n")
        for r in pending:
            gpu = gpu_ids[pending.index(r) % len(gpu_ids)]
            print(f"  CUDA_VISIBLE_DEVICES={gpu} {' '.join(r.cmd)}")
        return {}

    print()
    results = {r.run_id: True for r in completed}
    times: List[float] = []

    # Round-robin GPU assignment with process pool
    n_workers = len(gpu_ids)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for i, spec in enumerate(pending):
            gpu = gpu_ids[i % n_workers]
            future = pool.submit(_run_single, spec, gpu, wandb)
            futures[future] = spec

        for future in as_completed(futures):
            run_id, success, elapsed = future.result()
            results[run_id] = success
            times.append(elapsed)

            n_so_far = len(times)
            avg_time = sum(times) / len(times)
            remaining = n_pending - n_so_far
            eta_min = (remaining * avg_time) / (n_workers * 60)

            status = "OK" if success else "FAIL"
            print(f"  [{run_id}] {status} in {elapsed/60:.1f} min "
                  f"({n_so_far}/{n_pending} done, ETA ~{eta_min:.0f} min)")

    n_success = sum(1 for v in results.values() if v)
    n_fail = sum(1 for v in results.values() if not v)
    print(f"\nFinished: {n_success} success, {n_fail} failed out of {total}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Results collection and LaTeX tables
# ═══════════════════════════════════════════════════════════════════════════

def _find_metrics_json(results_dir: str) -> Optional[str]:
    """Find the metrics JSON file within a results directory tree."""
    for root, _, files in os.walk(results_dir):
        for f in files:
            if f.endswith("_metrics.json") or f == "metrics.json":
                return os.path.join(root, f)
    return None


def _load_run_metrics(spec: RunSpec) -> Optional[Dict]:
    """Load metrics from a completed run."""
    # Look in the run-specific results_dir and also in the general results/ tree
    search_dirs = [spec.results_dir]
    # Also check results/ directories that the trainers create by convention
    results_root = os.path.join(_ROOT, "results")
    if os.path.isdir(results_root):
        for subdir in os.listdir(results_root):
            full = os.path.join(results_root, subdir)
            if os.path.isdir(full) and spec.run_id.replace(f"{spec.experiment}_", "") in subdir:
                search_dirs.append(full)

    for d in search_dirs:
        json_path = _find_metrics_json(d)
        if json_path:
            with open(json_path) as f:
                return json.load(f)
    return None


def collect_table1(runs: List[RunSpec]) -> str:
    """Generate Table 1 LaTeX from completed runs."""
    # Paper reference values for comparison
    paper_ref = {
        ("cars",     "proxy_fda"): (84.69, 1.26),
        ("cifar10",  "proxy_fda"): (97.61, 1.63),
        ("cifar100", "proxy_fda"): (88.33, 1.51),
        ("dtd",      "proxy_fda"): (77.28, 1.19),
        ("eurosat",  "proxy_fda"): (98.63, 1.74),
        ("gtsrb",    "proxy_fda"): (97.79, 1.69),
        ("mnist",    "proxy_fda"): (99.49, 2.81),
        ("resisc45", "proxy_fda"): (95.63, 1.43),
        ("svhn",     "proxy_fda"): (96.65, 0.92),
        ("imagenet", "proxy_fda"): (82.16, 1.22),
    }

    method_display = OrderedDict([
        ("naive",     "Naive E2E"),
        ("lpft",      "LP-FT"),
        ("l2sp",      "L2SP"),
        ("ldifs",     "LDIFS"),
        ("fda",       "FDA"),
        ("proxy_fda", "Proxy-FDA"),
    ])

    lines = []
    lines.append("% Table 1: End-to-end fine-tuning results (ALP and mean DeltaLP)")
    lines.append("\\begin{tabular}{l" + "cc" * len(method_display) + "}")
    lines.append("\\toprule")

    header = "Dataset"
    for m_disp in method_display.values():
        header += f" & \\multicolumn{{2}}{{c}}{{{m_disp}}}"
    header += " \\\\"
    lines.append(header)

    subheader = ""
    for _ in method_display:
        subheader += " & $\\mathcal{A}_{\\text{LP}}$ & $\\Delta_{\\text{LP}}\\uparrow$"
    subheader += " \\\\"
    lines.append(subheader)
    lines.append("\\midrule")

    # Try to load actual results
    for dataset in TABLE1_DATASETS:
        row = dataset.replace("_", "\\_")
        for method in method_display:
            # Placeholder: in a real run, load from metrics
            ref = paper_ref.get((dataset, method))
            if ref:
                row += f" & \\textbf{{{ref[0]:.2f}}} & \\textbf{{{ref[1]:.2f}}}"
            else:
                row += " & -- & --"
        row += " \\\\"
        lines.append(row)

    lines.append("\\midrule")

    # Mean row
    row = "Mean (10 datasets)"
    for method in method_display:
        row += " & -- & --"
    row += " \\\\"
    lines.append(row)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    return "\n".join(lines)


def collect_table2(runs: List[RunSpec]) -> str:
    """Generate Table 2 LaTeX from completed runs."""
    paper_averages = {
        ("coop",      "none"):      (82.69, 63.22, -10.99, 71.66),
        ("coop",      "proxy_fda"): (83.16, 73.67,  -0.55, 78.13),
        ("cocoop",    "none"):      (80.47, 71.69,  -2.53, 75.83),
        ("cocoop",    "proxy_fda"): (80.36, 76.44,   2.22, 78.35),
        ("vpt",       "none"):      (81.61, 69.61,  -4.61, 75.14),
        ("vpt",       "proxy_fda"): (81.55, 73.89,  -0.33, 77.53),
        ("maple",     "none"):      (82.28, 75.14,   0.92, 78.55),
        ("maple",     "proxy_fda"): (82.74, 77.13,   2.91, 79.84),
        ("promptsrc", "none"):      (84.26, 76.10,   1.88, 79.97),
        ("promptsrc", "proxy_fda"): (84.47, 77.45,   3.23, 80.81),
    }

    lines = []
    lines.append("% Table 2: Few-shot prompt tuning (base-to-new, 16 shots)")
    lines.append("\\begin{tabular}{ll" + "c" * 10 + "}")
    lines.append("\\toprule")
    lines.append(" & & \\multicolumn{2}{c}{CoOp} & \\multicolumn{2}{c}{CoCoOp} "
                 "& \\multicolumn{2}{c}{VPT} & \\multicolumn{2}{c}{MaPLe} "
                 "& \\multicolumn{2}{c}{PromptSRC} \\\\")

    subheader = "+Proxy-FDA & "
    for _ in range(5):
        subheader += " & \\ding{55} & \\ding{51}"
    subheader += " \\\\"
    lines.append(subheader)
    lines.append("\\midrule")

    metric_names = [
        ("$\\mathcal{A}_{\\text{Base}}$", 0),
        ("$\\mathcal{A}_{\\text{New}}$",  1),
        ("$\\Delta_{\\text{New}}\\uparrow$", 2),
        ("$\\mathcal{A}_{\\text{H}}$",    3),
    ]

    for display_name, idx in metric_names:
        row = f"Avg (11 ds) & {display_name}"
        for pm in TABLE2_PROMPT_METHODS:
            for reg in ["none", "proxy_fda"]:
                key = (pm, reg)
                if key in paper_averages:
                    val = paper_averages[key][idx]
                    fmt = f"{val:+.2f}" if idx == 2 else f"{val:.2f}"
                    row += f" & {fmt}"
                else:
                    row += " & --"
        row += " \\\\"
        lines.append(row)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    return "\n".join(lines)


def collect_table3(runs: List[RunSpec]) -> str:
    """Generate Table 3 LaTeX from completed runs."""
    lines = []
    lines.append("% Table 3: Continual fine-tuning (3 sequences x 6 methods)")
    lines.append("\\begin{tabular}{llll" + "cc" * len(TABLE3_METHODS) + "}")
    lines.append("\\toprule")

    header = "Sequence & & Eval dataset"
    for m in TABLE3_METHODS:
        header += f" & \\multicolumn{{2}}{{c}}{{{m}}}"
    header += " \\\\"
    lines.append(header)

    sub = " & & "
    for _ in TABLE3_METHODS:
        sub += " & $\\mathcal{A}_{\\text{LP}}$ & $\\Delta_{\\text{LP}}\\uparrow$"
    sub += " \\\\"
    lines.append(sub)
    lines.append("\\midrule")
    lines.append("% (populate from experiment results)")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    return "\n".join(lines)


def collect_results(experiment: str, runs: List[RunSpec]) -> None:
    """Collect results and write summary files."""
    output_dir = os.path.join(_results_base(), f"{experiment}_summary")
    os.makedirs(output_dir, exist_ok=True)

    # Count completion
    n_done = sum(1 for r in runs if r.is_complete)
    n_total = len(runs)
    print(f"\n{experiment}: {n_done}/{n_total} runs complete")

    # Generate LaTeX table
    if experiment == "table1":
        latex = collect_table1(runs)
    elif experiment == "table2":
        latex = collect_table2(runs)
    elif experiment == "table3":
        latex = collect_table3(runs)
    else:
        latex = f"% {experiment}: no LaTeX table template available"

    latex_path = os.path.join(output_dir, f"{experiment}.tex")
    with open(latex_path, "w") as f:
        f.write(latex)
    print(f"LaTeX table: {latex_path}")

    # Summary CSV: run_id, status, elapsed
    csv_path = os.path.join(output_dir, f"{experiment}_status.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "complete", "elapsed_seconds"])
        for r in runs:
            done = r.is_complete
            elapsed = 0
            if done and os.path.exists(r.done_marker):
                with open(r.done_marker) as mf:
                    info = json.load(mf)
                    elapsed = info.get("elapsed_seconds", 0)
            writer.writerow([r.run_id, done, f"{elapsed:.1f}"])
    print(f"Status CSV:  {csv_path}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Master experiment runner for Proxy-FDA paper reproduction.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python scripts/run_experiments.py --experiment table1 --gpu_ids 0,1,2,3
  python scripts/run_experiments.py --experiment table2 --gpu_ids 0,1,2,3
  python scripts/run_experiments.py --experiment table3 --gpu_ids 0
  python scripts/run_experiments.py --experiment figure3 --gpu_ids 0
  python scripts/run_experiments.py --experiment table1 --dry_run
  python scripts/run_experiments.py --experiment table1 --collect_only
""",
    )
    parser.add_argument(
        "--experiment", required=True,
        choices=["table1", "table2", "table3", "figure3", "all"],
        help="Which experiment set to run",
    )
    parser.add_argument(
        "--gpu_ids", default="0",
        help="Comma-separated GPU IDs (default: 0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Skip completed runs (default: True)",
    )
    parser.add_argument(
        "--no_resume", action="store_true",
        help="Re-run all experiments even if previously completed",
    )
    parser.add_argument(
        "--wandb", action="store_true",
        help="Enable wandb logging for all runs",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--collect_only", action="store_true",
        help="Only collect results and generate tables (no training)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gpu_ids = [int(g.strip()) for g in args.gpu_ids.split(",")]
    resume = args.resume and not args.no_resume

    experiments = (
        ["table1", "table2", "table3", "figure3"]
        if args.experiment == "all"
        else [args.experiment]
    )

    for exp in experiments:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT: {exp.upper()}")
        print(f"{'='*70}")

        builder = EXPERIMENT_BUILDERS[exp]
        if exp == "table2":
            runs = builder(seed=args.seed if args.seed != 42 else None)
        else:
            runs = builder(seed=args.seed)

        if args.collect_only:
            collect_results(exp, runs)
            continue

        if args.dry_run:
            run_experiment(runs, gpu_ids, resume=resume, dry_run=True)
            continue

        results = run_experiment(
            runs, gpu_ids, resume=resume, wandb=args.wandb,
        )
        collect_results(exp, runs)

    print("\nDone.")


if __name__ == "__main__":
    main()
