"""Advanced managerial decision-support analyses for single-depot CVRP.

All functions operate strictly in memory on parsed CVRPInstance objects and
validated routing plans. Every heuristic or simulated output is explicitly
labeled as 'Current plan', 'Estimate', or 'Hypothetical scenario'.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from vrp_parser import CVRPInstance, build_scenario_instance, compute_distance_matrices
from vrp_solver import DEFAULT_ENGINE, SolveResult, solve_cvrp
from vrp_validator import ValidationResult, validate_solution


@dataclass
class CostAssumptions:
    """Optional economic and emissions assumptions for managerial reporting."""

    fixed_cost_per_vehicle: float = 0.0
    cost_per_distance: float = 0.0
    co2_per_distance: float = 0.0
    currency_symbol: str = "$"
    co2_unit: str = "kg"

    @property
    def has_cost_model(self) -> bool:
        return self.fixed_cost_per_vehicle > 0.0 or self.cost_per_distance > 0.0

    @property
    def has_co2_model(self) -> bool:
        return self.co2_per_distance > 0.0


def evaluate_plan_economics(
    total_distance: int | float,
    vehicles_used: int,
    assumptions: CostAssumptions,
) -> dict[str, float]:
    """Compute vehicle cost, distance cost, total cost, and CO2 emissions."""
    veh_cost = float(vehicles_used) * float(assumptions.fixed_cost_per_vehicle)
    dist_cost = float(total_distance) * float(assumptions.cost_per_distance)
    total_cost = veh_cost + dist_cost
    co2 = float(total_distance) * float(assumptions.co2_per_distance)
    return {
        "vehicle_cost": round(veh_cost, 2),
        "distance_cost": round(dist_cost, 2),
        "total_cost": round(total_cost, 2),
        "co2_emissions": round(co2, 2),
    }


def compute_cost_to_serve(
    instance: CVRPInstance,
    routes: list[list[int]],
    assumptions: CostAssumptions | None = None,
) -> pd.DataFrame:
    """Compute marginal removal saving d(prev,i) + d(i,next) - d(prev,next) per customer.

    Uses the exact TSPLIB EUC_2D integer distance matrix. This is a marginal
    estimate with all other routes and visit sequences held fixed.
    """
    dist_int, _ = compute_distance_matrices(instance.coords)
    id_to_idx = instance.id_to_index
    cost_per_dist = assumptions.cost_per_distance if assumptions else 0.0

    rows: list[dict] = []
    for r_idx, route in enumerate(routes, start=1):
        if len(route) < 3:
            continue
        for pos in range(1, len(route) - 1):
            prev_id = route[pos - 1]
            curr_id = route[pos]
            next_id = route[pos + 1]
            ip = id_to_idx[prev_id]
            ic = id_to_idx[curr_id]
            inx = id_to_idx[next_id]

            saving = int(dist_int[ip, ic]) + int(dist_int[ic, inx]) - int(dist_int[ip, inx])
            demand = float(instance.demands[ic])
            saving_per_demand = round(saving / demand, 4) if demand > 0 else float("nan")
            row = {
                "node_id": curr_id,
                "route": r_idx,
                "visit_position": pos,
                "demand": round(demand, 4),
                "removal_saving_dist": saving,
                "cost_per_unit_demand": saving_per_demand,
                "x": float(instance.coords[ic, 0]),
                "y": float(instance.coords[ic, 1]),
            }
            if cost_per_dist > 0.0:
                row["marginal_cost"] = round(saving * cost_per_dist, 2)
                row["marginal_cost_per_demand"] = (
                    round((saving * cost_per_dist) / demand, 4) if demand > 0 else float("nan")
                )
            rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["cost_per_unit_demand", "removal_saving_dist"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)
    return df


def run_fleet_tradeoff(
    instance: CVRPInstance,
    min_fleet: int,
    max_fleet: int,
    per_point_time_limit: float = 5.0,
    seed: int = 42,
    engine: str = DEFAULT_ENGINE,
    effort: str = "Balanced",
    assumptions: CostAssumptions | None = None,
) -> dict:
    """Re-solve across a range of fleet limits and evaluate distance vs. total cost.

    Returns a dictionary containing the approximate trade-off DataFrame,
    the cost-minimizing fleet size (if cost model active and feasible points exist),
    and per-point validation results.
    """
    assump = assumptions or CostAssumptions()
    per_pt = max(1.0, min(10.0, float(per_point_time_limit)))
    lo = max(1, int(min_fleet))
    hi = max(lo, int(max_fleet))

    rows: list[dict] = []
    for k in range(lo, hi + 1):
        res = solve_cvrp(
            instance,
            time_limit=per_pt,
            seed=seed,
            effort=effort,
            max_vehicles=k,
            engine=engine,
        )
        if res.proven_infeasible:
            rows.append(
                {
                    "fleet_limit": k,
                    "feasible": False,
                    "proven_infeasible": True,
                    "vehicles_used": 0,
                    "distance": None,
                    "total_cost": None,
                    "co2_emissions": None,
                    "elapsed_time_s": res.total_time,
                    "status": res.status_message,
                }
            )
            continue

        val = validate_solution(
            instance,
            res.routes,
            reported_distance=res.total_distance,
            max_vehicles=k,
        )
        is_feas = val.is_feasible and res.feasible_under_constraints
        econ = evaluate_plan_economics(res.total_distance, res.vehicles_used, assump)
        rows.append(
            {
                "fleet_limit": k,
                "feasible": is_feas,
                "proven_infeasible": False,
                "vehicles_used": res.vehicles_used,
                "distance": res.total_distance if is_feas else None,
                "total_cost": econ["total_cost"] if (is_feas and assump.has_cost_model) else None,
                "co2_emissions": econ["co2_emissions"] if (is_feas and assump.has_co2_model) else None,
                "elapsed_time_s": res.total_time,
                "status": "Feasible" if is_feas else (val.violations[0] if val.violations else res.status_message),
            }
        )

    df = pd.DataFrame(rows)

    # Compute marginal distance saving per additional vehicle across feasible points
    marginal_savings: list[float | None] = [None] * len(df)
    prev_k: int | None = None
    prev_d: float | None = None
    for idx, row in df.iterrows():
        if row["feasible"] and row["distance"] is not None:
            cur_k = int(row["fleet_limit"])
            cur_d = float(row["distance"])
            if prev_k is not None and prev_d is not None and cur_k > prev_k:
                marginal_savings[idx] = round((prev_d - cur_d) / (cur_k - prev_k), 2)
            prev_k = cur_k
            prev_d = cur_d
    df["marginal_dist_saving_per_veh"] = marginal_savings

    best_cost_fleet: int | None = None
    best_dist_fleet: int | None = None
    feas_df = df[df["feasible"] & df["distance"].notna()]
    if not feas_df.empty:
        best_dist_fleet = int(feas_df.loc[feas_df["distance"].idxmin(), "fleet_limit"])
        if assump.has_cost_model and feas_df["total_cost"].notna().any():
            best_cost_fleet = int(feas_df.loc[feas_df["total_cost"].idxmin(), "fleet_limit"])

    return {
        "label": "Estimate (Approximate heuristic trade-off curve)",
        "table": df,
        "best_cost_fleet": best_cost_fleet,
        "best_dist_fleet": best_dist_fleet,
        "per_point_time_limit": per_pt,
        "seed": seed,
        "engine": engine,
    }


def run_demand_risk_mc(
    instance: CVRPInstance,
    routes: list[list[int]],
    cv_pct: float = 15.0,
    n_runs: int = 1000,
    seed: int = 42,
) -> dict:
    """Vectorized Monte Carlo demand risk simulation on fixed routes.

    Customer demands are perturbed independently with Normal(1, cv^2) truncated at 0.
    """
    n_runs = max(100, min(10000, int(n_runs)))
    cv = max(0.0, float(cv_pct)) / 100.0
    cap = float(instance.capacity)
    id_to_idx = instance.id_to_index
    rng = np.random.default_rng(int(seed))

    nonempty = [r for r in routes if len(r) >= 3]
    if not nonempty:
        return {
            "label": "Estimate (Monte Carlo simulation on fixed routes)",
            "plan_overflow_prob_pct": 0.0,
            "expected_total_excess": 0.0,
            "route_risk_table": pd.DataFrame(),
            "cv_pct": cv_pct,
            "n_runs": n_runs,
            "seed": seed,
        }

    # Build route-customer matrix for vectorized simulation
    route_demands_list: list[np.ndarray] = []
    for r in nonempty:
        d_vec = np.array([float(instance.demands[id_to_idx[nid]]) for nid in r[1:-1]], dtype=np.float64)
        route_demands_list.append(d_vec)

    any_route_overflow = np.zeros(n_runs, dtype=bool)
    total_excess_per_run = np.zeros(n_runs, dtype=np.float64)
    route_rows: list[dict] = []

    for r_idx, (r, d_vec) in enumerate(zip(nonempty, route_demands_list), start=1):
        nominal_load = float(np.sum(d_vec))
        if cv == 0.0:
            sim_loads = np.full(n_runs, nominal_load, dtype=np.float64)
        else:
            # Shape: (n_runs, len(d_vec)), truncated at 0
            multipliers = np.maximum(0.0, 1.0 + rng.normal(0.0, cv, size=(n_runs, len(d_vec))))
            sim_loads = multipliers @ d_vec

        excess = np.maximum(0.0, sim_loads - cap)
        overflow_mask = sim_loads > cap + 1e-9
        any_route_overflow |= overflow_mask
        total_excess_per_run += excess

        overflow_prob = float(np.mean(overflow_mask) * 100.0)
        exp_excess = float(np.mean(excess))
        p95_load = float(np.percentile(sim_loads, 95))
        max_load = float(np.max(sim_loads))
        route_rows.append(
            {
                "vehicle": r_idx,
                "stops": len(d_vec),
                "nominal_load": round(nominal_load, 2),
                "capacity": cap,
                "nominal_util_pct": round(nominal_load / cap * 100.0, 2) if cap > 0 else 0.0,
                "overflow_prob_pct": round(overflow_prob, 2),
                "expected_excess_load": round(exp_excess, 3),
                "p95_simulated_load": round(p95_load, 2),
                "max_simulated_load": round(max_load, 2),
            }
        )

    risk_df = pd.DataFrame(route_rows).sort_values(
        by=["overflow_prob_pct", "expected_excess_load", "nominal_util_pct"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    return {
        "label": "Estimate (Monte Carlo simulation on fixed routes)",
        "plan_overflow_prob_pct": round(float(np.mean(any_route_overflow) * 100.0), 2),
        "expected_total_excess": round(float(np.mean(total_excess_per_run)), 3),
        "route_risk_table": risk_df,
        "cv_pct": float(cv_pct),
        "n_runs": n_runs,
        "seed": int(seed),
    }


class PlanParseError(ValueError):
    """Raised when an uploaded external routing plan (.sol or .csv) cannot be parsed."""


def parse_external_plan(
    raw_bytes: bytes,
    filename: str,
    instance: CVRPInstance,
    id_convention: str = "auto",
) -> dict:
    """Parse an external routing plan (.sol CVRPLIB format or CSV) without repairing it.

    id_convention:
      - 'auto': auto-detect between 'original' (TSPLIB node IDs) and 'cvrplib_offset'
                (1..n customer numbering shifted by +1 when depot is node 1).
      - 'original': interpret IDs directly as TSPLIB node IDs.
      - 'cvrplib_offset': shift customer IDs by +1 (standard CVRPLIB .sol convention when depot=1).
    """
    if not raw_bytes or not raw_bytes.strip():
        raise PlanParseError("The uploaded plan file is empty.")
    if b"\x00" in raw_bytes:
        raise PlanParseError("The uploaded plan file appears to be binary (non-text).")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise PlanParseError("Could not decode the uploaded plan file as text.") from exc

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    raw_routes: list[list[int]] = []
    reported_cost: int | None = None

    if ext == "sol":
        route_pat = re.compile(r"^\s*Route\s*#?\s*\d+\s*:\s*(.*)$", re.IGNORECASE)
        cost_pat = re.compile(r"^\s*Cost\s*:?\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.IGNORECASE)
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            m = route_pat.match(s)
            if m:
                tokens = m.group(1).strip().split()
                if not tokens:
                    raw_routes.append([])
                    continue
                try:
                    raw_routes.append([int(t) for t in tokens])
                except ValueError as exc:
                    raise PlanParseError(f"Non-integer node ID in .sol route line: '{s}'.") from exc
                continue
            cm = cost_pat.match(s)
            if cm:
                reported_cost = int(round(float(cm.group(1))))
        if not raw_routes:
            raise PlanParseError(
                "No 'Route #k: ...' lines found in the .sol file. Expected CVRPLIB .sol format."
            )
    elif ext == "csv":
        reader = list(csv.reader(io.StringIO(text)))
        nonempty_rows = [[c.strip() for c in row if c.strip() != ""] for row in reader]
        nonempty_rows = [r for r in nonempty_rows if r]
        if not nonempty_rows:
            raise PlanParseError("The uploaded CSV plan contains no data rows.")

        header_lower = [c.lower() for c in nonempty_rows[0]]
        # Format A: columns like route, node_id (or vehicle, customer / sequence)
        if any(h in ("route", "vehicle", "route_id", "vehicle_id") for h in header_lower):
            r_col = next(
                i for i, h in enumerate(header_lower)
                if h in ("route", "vehicle", "route_id", "vehicle_id")
            )
            if any(h in ("sequence", "nodes", "route_sequence", "node_ids") for h in header_lower):
                s_col = next(
                    i for i, h in enumerate(header_lower)
                    if h in ("sequence", "nodes", "route_sequence", "node_ids")
                )
                for row in nonempty_rows[1:]:
                    if len(row) <= s_col:
                        continue
                    seq_str = row[s_col].replace("->", " ").replace(",", " ").replace(";", " ")
                    try:
                        raw_routes.append([int(tok) for tok in seq_str.split() if tok])
                    except ValueError as exc:
                        raise PlanParseError(f"Non-integer node ID in CSV sequence: '{row[s_col]}'.") from exc
            elif any(h in ("node_id", "node", "customer", "customer_id") for h in header_lower):
                n_col = next(
                    i for i, h in enumerate(header_lower)
                    if h in ("node_id", "node", "customer", "customer_id")
                )
                grouped: dict[str, list[int]] = {}
                for row in nonempty_rows[1:]:
                    if len(row) <= max(r_col, n_col):
                        continue
                    rk = row[r_col]
                    try:
                        nid = int(row[n_col])
                    except ValueError as exc:
                        raise PlanParseError(f"Non-integer node ID '{row[n_col]}' in CSV.") from exc
                    grouped.setdefault(rk, []).append(nid)
                raw_routes = list(grouped.values())
            else:
                raise PlanParseError(
                    "CSV header recognized a route/vehicle column, but no 'node_id' or 'sequence' column was found."
                )
        else:
            # Format B: each row is a route of integer node IDs
            for line_no, row in enumerate(nonempty_rows, start=1):
                try:
                    raw_routes.append([int(tok) for tok in row])
                except ValueError as exc:
                    raise PlanParseError(
                        f"Malformed CSV row {line_no}: expected integer node IDs, got {row}."
                    ) from exc
    else:
        raise PlanParseError(
            f"Unsupported plan file type '.{ext}'. Please upload a CVRPLIB '.sol' file or a '.csv' file."
        )

    # Detect ID convention
    customer_id_set = {instance.node_ids[i] for i in instance.customer_indices}
    depot_id = instance.depot_id
    all_raw_ids = [nid for r in raw_routes for nid in r]
    detected = "original"

    if id_convention == "auto":
        # In CVRPLIB .sol files, customers are often numbered 1..N_cust while depot is 1 and TSPLIB customers are 2..N_cust+1
        if (
            ext == "sol"
            and depot_id == 1
            and all_raw_ids
            and min(all_raw_ids) == 1
            and max(all_raw_ids) == instance.num_customers
            and (instance.num_customers + 1) in customer_id_set
            and 1 not in customer_id_set
        ):
            detected = "cvrplib_offset"
        else:
            detected = "original"
    else:
        detected = id_convention

    # Apply convention (wrap with depot for .sol routes, which omit depot endpoints by CVRPLIB standard)
    formatted_routes: list[list[int]] = []
    for r in raw_routes:
        if not r:
            formatted_routes.append([])
            continue
        if detected == "cvrplib_offset":
            mapped = [nid + 1 for nid in r]
            formatted_routes.append([depot_id] + mapped + [depot_id])
        else:
            if ext == "sol":
                # CVRPLIB .sol omits depot at start/end unless already included
                if r[0] == depot_id and r[-1] == depot_id:
                    formatted_routes.append(list(r))
                else:
                    formatted_routes.append([depot_id] + list(r) + [depot_id])
            else:
                # CSV: preserve exact IDs, only wrap with depot if neither endpoint is depot
                if r[0] == depot_id and r[-1] == depot_id:
                    formatted_routes.append(list(r))
                elif depot_id not in r:
                    formatted_routes.append([depot_id] + list(r) + [depot_id])
                else:
                    # Do NOT repair malformed endpoints! Pass directly to checker.
                    formatted_routes.append(list(r))

    validation = validate_solution(
        instance,
        formatted_routes,
        reported_distance=None,
    )

    return {
        "filename": filename,
        "detected_convention": detected,
        "routes": formatted_routes,
        "reported_cost": reported_cost,
        "validation": validation,
        "vehicles_used": len([r for r in formatted_routes if len(r) > 0]),
    }


def compute_depot_suggestions(instance: CVRPInstance) -> dict[str, tuple[float, float]]:
    """Compute demand-weighted centroid and Weiszfeld geometric median of customers."""
    c_idx = instance.customer_indices
    pts = instance.coords[c_idx].astype(np.float64)
    w = instance.demands[c_idx].astype(np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.ones(len(c_idx), dtype=np.float64)
        w_sum = float(len(c_idx))

    # Demand-weighted centroid
    centroid = (w[:, None] * pts).sum(axis=0) / w_sum

    # Demand-weighted Weiszfeld geometric median
    cur = centroid.copy()
    eps = 1e-6
    for _ in range(200):
        diff = pts - cur
        dists = np.hypot(diff[:, 0], diff[:, 1])
        inv = w / np.maximum(dists, eps)
        nxt = (inv[:, None] * pts).sum(axis=0) / float(np.sum(inv))
        if float(np.hypot(nxt[0] - cur[0], nxt[1] - cur[1])) < 1e-5:
            cur = nxt
            break
        cur = nxt

    return {
        "current_depot": (
            round(float(instance.coords[instance.depot_index, 0]), 2),
            round(float(instance.coords[instance.depot_index, 1]), 2),
        ),
        "demand_weighted_centroid": (round(float(centroid[0]), 2), round(float(centroid[1]), 2)),
        "weiszfeld_geometric_median": (round(float(cur[0]), 2), round(float(cur[1]), 2)),
    }


def run_depot_whatif(
    instance: CVRPInstance,
    new_depot_coords: tuple[float, float],
    time_limit: float = 10.0,
    seed: int = 42,
    engine: str = DEFAULT_ENGINE,
    effort: str = "Balanced",
) -> dict:
    """Build a hypothetical scenario with moved depot coordinates and re-optimize."""
    scen_inst = build_scenario_instance(
        instance,
        capacity=instance.capacity,
        depot_coords=new_depot_coords,
    )
    res = solve_cvrp(
        scen_inst,
        time_limit=min(30.0, float(time_limit)),
        seed=seed,
        effort=effort,
        engine=engine,
    )
    val = validate_solution(scen_inst, res.routes, reported_distance=res.total_distance)
    return {
        "label": "Hypothetical scenario (Relocated depot)",
        "new_depot_coords": (round(float(new_depot_coords[0]), 2), round(float(new_depot_coords[1]), 2)),
        "scenario_instance": scen_inst,
        "result": res,
        "validation": val,
    }


def generate_management_insights(
    instance: CVRPInstance,
    baseline_res: SolveResult,
    baseline_val: ValidationResult,
    assumptions: CostAssumptions,
    reference_value: int | None = None,
    scenarios: dict[str, dict] | None = None,
    cost_to_serve_df: pd.DataFrame | None = None,
    fleet_tradeoff: dict | None = None,
    demand_risk: dict | None = None,
    plan_comparison: dict | None = None,
    depot_whatif: dict | None = None,
    underutil_threshold_pct: float = 70.0,
) -> list[dict[str, str]]:
    """Generate dynamic, plain-English managerial insights from actual results.

    Nothing is hard-coded. Each insight carries a category, tag
    ('Current plan', 'Estimate', or 'Hypothetical scenario'), and narrative text.
    """
    insights: list[dict[str, str]] = []

    # 1. Baseline Plan Quality & Fleet Efficiency
    stats = baseline_val.route_stats
    utils = [s["utilization_pct"] for s in stats] if stats else [0.0]
    dists = [s["distance"] for s in stats] if stats else [0]
    avg_util = sum(utils) / len(utils)
    min_util = min(utils)
    max_util = max(utils)
    under_count = sum(1 for u in utils if u < underutil_threshold_pct)
    veh_gap = baseline_res.vehicles_used - instance.min_vehicles_lb

    base_text = (
        f"The current heuristic plan serves all **{instance.num_customers:,} customers** using "
        f"**{baseline_res.vehicles_used} vehicles** (capacity lower bound: {instance.min_vehicles_lb}, "
        f"gap: +{veh_gap} vehicle{'s' if veh_gap != 1 else ''}) for a total integer distance of "
        f"**{baseline_res.total_distance:,}** — a **{baseline_res.improvement_pct:.2f}%** reduction "
        f"compared with the Clarke-Wright constructive baseline ({baseline_res.constructive_distance:,}). "
        f"Independent feasibility verification: **{'PASSED' if baseline_val.is_feasible else 'FAILED'}**."
    )
    if reference_value and reference_value > 0:
        dev = 100.0 * (baseline_res.total_distance - reference_value) / reference_value
        base_text += (
            f" Relative to the user-supplied reference value ({reference_value:,}, best-known benchmark, "
            f"not a proven optimum), the deviation is **{dev:+.2f}%**."
        )
    insights.append({"category": "Baseline Routing Plan", "tag": "Current plan", "text": base_text})

    # 2. Fleet Utilization & Route Balance
    mean_d = sum(dists) / len(dists)
    long_threshold = mean_d * 1.35
    long_routes = [s["vehicle"] for s in stats if s["distance"] > long_threshold]
    util_text = (
        f"Average vehicle capacity utilization is **{avg_util:.1f}%** (range **{min_util:.1f}%–{max_util:.1f}%**). "
        f"**{under_count}** route(s) operate below the {underutil_threshold_pct:.0f}% utilization flag"
    )
    if long_routes:
        util_text += (
            f", and **{len(long_routes)}** route(s) (Vehicles {', '.join(map(str, long_routes[:5]))}"
            f"{'...' if len(long_routes) > 5 else ''}) exceed 135% of the average route distance ({mean_d:,.0f})."
        )
    else:
        util_text += ", and route lengths are well balanced with no extreme outliers (>135% of mean)."
    insights.append({"category": "Capacity Utilization & Balance", "tag": "Current plan", "text": util_text})

    # 3. Cost-to-Serve
    if cost_to_serve_df is not None and not cost_to_serve_df.empty:
        top = cost_to_serve_df.iloc[0]
        top5_saving = int(cost_to_serve_df.head(5)["removal_saving_dist"].sum())
        pct_of_total = (top5_saving / baseline_res.total_distance * 100.0) if baseline_res.total_distance > 0 else 0.0
        insights.append(
            {
                "category": "Cost-to-Serve Concentration",
                "tag": "Estimate",
                "text": (
                    f"Holding all other routes fixed, the highest cost-to-serve customer is **Node {int(top['node_id'])}** "
                    f"(Route {int(top['route'])}, demand {top['demand']:g}) with a marginal removal saving of "
                    f"**{int(top['removal_saving_dist']):,} distance units** ({top['cost_per_unit_demand']:.2f} per demand unit). "
                    f"The top 5 highest cost-to-serve customers account for an estimated **{top5_saving:,}** marginal distance "
                    f"({pct_of_total:.2f}% of total distance). Re-optimizing an exclusion scenario is required to confirm actual network savings."
                ),
            }
        )

    # 4. Demand Risk
    if demand_risk is not None and not demand_risk["route_risk_table"].empty:
        risk_tbl = demand_risk["route_risk_table"]
        top_r = risk_tbl.iloc[0]
        plan_p = demand_risk["plan_overflow_prob_pct"]
        exp_ex = demand_risk["expected_total_excess"]
        insights.append(
            {
                "category": "Demand Uncertainty & Overflow Risk",
                "tag": "Estimate",
                "text": (
                    f"Under **{demand_risk['cv_pct']:.1f}%** demand variation ({demand_risk['n_runs']:,} Monte Carlo runs, "
                    f"seed {demand_risk['seed']}) on the fixed baseline routes, the estimated probability that at least one "
                    f"vehicle overflows capacity is **{plan_p:.1f}%**, with an expected total excess load of **{exp_ex:.2f}** units. "
                    f"The riskiest route is **Vehicle {int(top_r['vehicle'])}** (nominal utilization {top_r['nominal_util_pct']:.1f}%, "
                    f"overflow probability {top_r['overflow_prob_pct']:.1f}%). Consider testing a safety-buffer scenario with reduced effective capacity."
                ),
            }
        )

    # 5. Fleet Trade-off
    if fleet_tradeoff is not None and not fleet_tradeoff["table"].empty:
        ft_df = fleet_tradeoff["table"]
        feas_ft = ft_df[ft_df["feasible"] & ft_df["distance"].notna()]
        if not feas_ft.empty:
            min_d_row = feas_ft.loc[feas_ft["distance"].idxmin()]
            msg = (
                f"Across the approximate fleet sweep ({int(ft_df['fleet_limit'].min())}–{int(ft_df['fleet_limit'].max())} vehicles, "
                f"{fleet_tradeoff['per_point_time_limit']:.0f}s per point), the lowest feasible distance observed was "
                f"**{int(min_d_row['distance']):,}** at a limit of **{int(min_d_row['fleet_limit'])}** vehicles."
            )
            if fleet_tradeoff.get("best_cost_fleet") is not None:
                c_row = feas_ft[feas_ft["fleet_limit"] == fleet_tradeoff["best_cost_fleet"]].iloc[0]
                msg += (
                    f" Under the current cost assumptions, the approximate cost-minimizing fleet limit is "
                    f"**{int(c_row['fleet_limit'])} vehicles** (estimated total cost "
                    f"**{assumptions.currency_symbol}{c_row['total_cost']:,.2f}**)."
                )
            insights.append({"category": "Fleet Size vs. Distance Trade-off", "tag": "Estimate", "text": msg})

    # 6. Saved Scenarios
    if scenarios:
        scen_lines = []
        for s_name, s_data in scenarios.items():
            s_res: SolveResult = s_data["result"]
            s_val: ValidationResult = s_data["validation"]
            if s_res.proven_infeasible or not s_val.is_feasible:
                scen_lines.append(f"**{s_name}** (infeasible/unsolved: {s_res.status_message})")
            else:
                d_diff = s_res.total_distance - baseline_res.total_distance
                d_pct = (d_diff / baseline_res.total_distance * 100.0) if baseline_res.total_distance > 0 else 0.0
                scen_lines.append(
                    f"**{s_name}** ({s_res.total_distance:,} dist, {d_diff:+,} / {d_pct:+.2f}%, {s_res.vehicles_used} veh)"
                )
        insights.append(
            {
                "category": "Scenario Comparisons",
                "tag": "Hypothetical scenario",
                "text": (
                    f"**{len(scenarios)}** hypothetical scenario(s) evaluated in this session: "
                    + "; ".join(scen_lines)
                    + ". Results reflect heuristic re-optimization under each scenario's stated assumptions."
                ),
            }
        )

    # 7. External Plan Comparison
    if plan_comparison is not None:
        ext_val: ValidationResult = plan_comparison["validation"]
        ext_dist = ext_val.recomputed_total_distance
        diff = ext_dist - baseline_res.total_distance
        pct = (diff / ext_dist * 100.0) if ext_dist > 0 else 0.0
        insights.append(
            {
                "category": "External Plan Comparison",
                "tag": "Current plan",
                "text": (
                    f"Compared against uploaded plan **{plan_comparison['filename']}** "
                    f"(checker status: **{'Feasible' if ext_val.is_feasible else 'Infeasible'}**, "
                    f"recomputed distance {ext_dist:,}, {plan_comparison['vehicles_used']} vehicles), "
                    f"the optimized plan changes total distance by **{-diff:+,}** ({pct:+.2f}% savings)."
                ),
            }
        )

    # 8. Depot What-if
    if depot_whatif is not None:
        dw_res: SolveResult = depot_whatif["result"]
        dw_val: ValidationResult = depot_whatif["validation"]
        coords = depot_whatif["new_depot_coords"]
        if dw_val.is_feasible:
            d_diff = dw_res.total_distance - baseline_res.total_distance
            d_pct = (d_diff / baseline_res.total_distance * 100.0) if baseline_res.total_distance > 0 else 0.0
            insights.append(
                {
                    "category": "Depot Relocation What-If",
                    "tag": "Hypothetical scenario",
                    "text": (
                        f"Relocating the depot to **({coords[0]:g}, {coords[1]:g})** produces a feasible hypothetical "
                        f"plan with distance **{dw_res.total_distance:,}** ({d_diff:+,} / {d_pct:+.2f}% vs. baseline, "
                        f"{dw_res.vehicles_used} vehicles). This is a hypothetical travel-distance estimate excluding facility/land costs."
                    ),
                }
            )

    return insights
