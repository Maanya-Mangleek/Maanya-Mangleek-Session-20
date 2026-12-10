"""Reproducible CLI entry point and multi-seed benchmark runner for the CVRP solver.

Uses the exact same parser, solver (`solve_cvrp`), and independent validator
(`validate_solution`) as the Streamlit application. Reference values, when
provided on the command line, are used strictly for post-hoc deviation reporting
and are never passed to the solver.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

from vrp_parser import parse_vrp_bytes
from vrp_solver import DEFAULT_ENGINE, ENGINE_LABELS, solve_cvrp
from vrp_validator import validate_solution


def _parse_ref_pairs(ref_args: list[str] | None) -> dict[str, int]:
    refs: dict[str, int] = {}
    if not ref_args:
        return refs
    for item in ref_args:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        refs[k.strip()] = int(float(v.strip()))
    return refs


def run_single(
    filepath: str,
    time_limit: float = 30.0,
    seed: int = 42,
    engine: str = DEFAULT_ENGINE,
    effort: str = "Balanced",
    show_routes: bool = True,
) -> dict:
    """Solve one .vrp file with application defaults and validate independently."""
    path = pathlib.Path(filepath)
    inst = parse_vrp_bytes(path.read_bytes(), path.name)
    res = solve_cvrp(
        inst,
        time_limit=time_limit,
        seed=seed,
        effort=effort,
        engine=engine,
    )
    val = validate_solution(inst, res.routes, reported_distance=res.total_distance)
    record = {
        "file": path.name,
        "instance_name": inst.name,
        "customers": inst.num_customers,
        "capacity": inst.capacity,
        "vehicle_lb": inst.min_vehicles_lb,
        "engine": engine,
        "seed": seed,
        "total_distance": res.total_distance,
        "constructive_distance": res.constructive_distance,
        "first_feasible_distance": res.first_feasible_distance,
        "vehicles_used": res.vehicles_used,
        "parse_time": inst.parse_time,
        "dist_matrix_time": res.dist_matrix_time,
        "construction_time": res.construction_time,
        "improvement_time": res.improvement_time,
        "total_time": res.total_time,
        "best_found_time": res.best_found_time,
        "feasible": val.is_feasible,
        "violations": val.violations,
        "convergence_history": res.convergence_history,
        "routes": res.routes if show_routes else [],
    }
    return record


def run_benchmark(
    files: list[str],
    engines: list[str],
    seeds: list[int],
    time_limit: float = 30.0,
    effort: str = "Balanced",
    references: dict[str, int] | None = None,
) -> list[dict]:
    """Run all specified engines across files and seeds and summarize statistics."""
    refs = references or {}
    summary_rows: list[dict] = []

    for fpath in files:
        path = pathlib.Path(fpath)
        inst = parse_vrp_bytes(path.read_bytes(), path.name)
        ref_val = refs.get(inst.name) or refs.get(path.stem) or refs.get(path.name)

        for eng in engines:
            run_dists: list[int] = []
            run_vehs: list[int] = []
            run_times: list[float] = []
            run_best_times: list[float] = []
            all_feasible = True

            for sd in seeds:
                res = solve_cvrp(
                    inst,
                    time_limit=time_limit,
                    seed=sd,
                    effort=effort,
                    engine=eng,
                )
                val = validate_solution(
                    inst, res.routes, reported_distance=res.total_distance
                )
                run_dists.append(res.total_distance)
                run_vehs.append(res.vehicles_used)
                run_times.append(res.total_time)
                run_best_times.append(res.best_found_time)
                all_feasible = all_feasible and val.is_feasible

                dev_str = ""
                if ref_val:
                    dev = 100.0 * (res.total_distance - ref_val) / ref_val
                    dev_str = f" | dev={dev:+.2f}%"
                print(
                    f"[{inst.name}] engine={eng:13s} seed={sd:2d} | "
                    f"dist={res.total_distance:6d} veh={res.vehicles_used:2d}/{inst.min_vehicles_lb:2d} "
                    f"feas={val.is_feasible} time={res.total_time:6.3f}s best@{res.best_found_time:6.3f}s{dev_str}",
                    flush=True,
                )

            best_d = min(run_dists)
            mean_d = statistics.mean(run_dists)
            worst_d = max(run_dists)
            row = {
                "instance": inst.name,
                "customers": inst.num_customers,
                "vehicle_lb": inst.min_vehicles_lb,
                "engine": eng,
                "seeds": list(seeds),
                "best_distance": best_d,
                "mean_distance": round(mean_d, 2),
                "worst_distance": worst_d,
                "vehicles_min": min(run_vehs),
                "vehicles_max": max(run_vehs),
                "mean_time_s": round(statistics.mean(run_times), 3),
                "max_time_s": round(max(run_times), 3),
                "mean_best_found_s": round(statistics.mean(run_best_times), 3),
                "all_feasible": all_feasible,
                "reference": ref_val,
                "best_dev_pct": round(100.0 * (best_d - ref_val) / ref_val, 2) if ref_val else None,
                "mean_dev_pct": round(100.0 * (mean_d - ref_val) / ref_val, 2) if ref_val else None,
                "worst_dev_pct": round(100.0 * (worst_d - ref_val) / ref_val, 2) if ref_val else None,
            }
            summary_rows.append(row)

    return summary_rows


def _print_markdown_table(rows: list[dict]) -> None:
    print("\n### Benchmark Summary Table\n")
    print(
        "| Instance | Engine | Best Dist | Mean Dist | Worst Dist | Veh (LB) | "
        "Mean Time (s) | Feasible | Ref | Best Dev (%) | Mean Dev (%) | Worst Dev (%) |"
    )
    print(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |"
    )
    for r in rows:
        veh_str = (
            f"{r['vehicles_min']} ({r['vehicle_lb']})"
            if r["vehicles_min"] == r["vehicles_max"]
            else f"{r['vehicles_min']}–{r['vehicles_max']} ({r['vehicle_lb']})"
        )
        ref_s = str(r["reference"]) if r["reference"] is not None else "—"
        bd = f"{r['best_dev_pct']:+.2f}%" if r["best_dev_pct"] is not None else "—"
        md = f"{r['mean_dev_pct']:+.2f}%" if r["mean_dev_pct"] is not None else "—"
        wd = f"{r['worst_dev_pct']:+.2f}%" if r["worst_dev_pct"] is not None else "—"
        print(
            f"| {r['instance']} | `{r['engine']}` | {r['best_distance']:,} | "
            f"{r['mean_distance']:,.2f} | {r['worst_distance']:,} | {veh_str} | "
            f"{r['mean_time_s']:.3f} | {'Yes' if r['all_feasible'] else 'NO'} | "
            f"{ref_s} | {bd} | {md} | {wd} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible CVRP solver CLI and multi-seed benchmark runner."
    )
    parser.add_argument(
        "--file",
        help="Solve a single .vrp file and output routes, timings, and validation.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        help="List of .vrp files for multi-engine, multi-seed benchmarking.",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=list(ENGINE_LABELS.keys()),
        choices=list(ENGINE_LABELS.keys()),
        help="Solver engines to benchmark.",
    )
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        choices=list(ENGINE_LABELS.keys()),
        help="Solver engine for single-file mode.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 1, 2],
        help="Random seeds for benchmarking (default: 42 1 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for single-file mode (default: 42).",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=30.0,
        help="Wall-clock time limit in seconds (max 30.0).",
    )
    parser.add_argument(
        "--effort",
        default="Balanced",
        choices=["Fast", "Balanced", "Thorough"],
        help="Local search neighborhood effort.",
    )
    parser.add_argument(
        "--ref",
        nargs="*",
        help="Optional reference values for reporting only, e.g. Instance_1=66154.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON.",
    )

    args = parser.parse_args(argv)

    if args.file:
        rec = run_single(
            args.file,
            time_limit=args.time_limit,
            seed=args.seed,
            engine=args.engine,
            effort=args.effort,
            show_routes=True,
        )
        if args.json:
            print(json.dumps(rec, indent=2))
        else:
            print(
                f"Instance: {rec['instance_name']} ({rec['customers']} customers, cap={rec['capacity']}, LB={rec['vehicle_lb']})"
            )
            print(
                f"Engine: {rec['engine']} | Seed: {rec['seed']} | Feasible: {rec['feasible']}"
            )
            print(
                f"Distance: {rec['total_distance']:,} (CW baseline: {rec['constructive_distance']:,}, "
                f"first feasible: {rec['first_feasible_distance']:,})"
            )
            print(
                f"Vehicles: {rec['vehicles_used']} | Total time: {rec['total_time']:.3f}s "
                f"(parse={rec['parse_time']:.3f}s, dm={rec['dist_matrix_time']:.3f}s, "
                f"cw={rec['construction_time']:.3f}s, imp={rec['improvement_time']:.3f}s, "
                f"best@{rec['best_found_time']:.3f}s)"
            )
            if rec["violations"]:
                print("Violations:", rec["violations"])
            for idx, r in enumerate(rec["routes"], start=1):
                print(f"Route #{idx}: {' '.join(str(n) for n in r)}")
        return 0 if rec["feasible"] else 1

    if args.files:
        refs = _parse_ref_pairs(args.ref)
        rows = run_benchmark(
            files=args.files,
            engines=args.engines,
            seeds=args.seeds,
            time_limit=args.time_limit,
            effort=args.effort,
            references=refs,
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            _print_markdown_table(rows)
        return 0 if all(r["all_feasible"] for r in rows) else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
