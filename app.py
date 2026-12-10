"""Interactive Vehicle Routing Decision-Support System (Streamlit Application).

Solves classical single-depot CVRP instances uploaded in TSPLIB .vrp format
using custom Python/NumPy heuristics within a strict 30-second wall-clock
budget, with independent feasibility verification and managerial analyses.

All user uploads and derived results are processed strictly in server memory
within `st.session_state` (no disk writes, no caching of user data).
"""

from __future__ import annotations

import hashlib
import io
import pandas as pd
import streamlit as st

from vrp_analytics import (
    CostAssumptions,
    PlanParseError,
    compute_cost_to_serve,
    compute_depot_suggestions,
    evaluate_plan_economics,
    generate_management_insights,
    parse_external_plan,
    run_demand_risk_mc,
    run_depot_whatif,
    run_fleet_tradeoff,
)
from vrp_parser import (
    CVRPInstance,
    VRPParseError,
    build_scenario_instance,
    parse_vrp_bytes,
)
from vrp_solver import DEFAULT_ENGINE, ENGINE_LABELS, SolveResult, solve_cvrp
from vrp_validator import ValidationResult, validate_solution
from vrp_viz import (
    build_convergence_chart,
    build_cost_to_serve_chart,
    build_cost_to_serve_map,
    build_demand_risk_chart,
    build_deviation_gauge,
    build_distance_bar_chart,
    build_fleet_tradeoff_chart,
    build_plan_comparison_waterfall,
    build_route_map,
    build_scenario_comparison_chart,
    build_utilization_bar_chart,
)

st.set_page_config(
    page_title="CVRP Decision-Support System",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session-state helpers (strictly in-memory, cleared when upload changes)
# ---------------------------------------------------------------------------
_DERIVED_KEYS = [
    "baseline_result",
    "baseline_validation",
    "scenarios",
    "cost_to_serve_df",
    "fleet_tradeoff",
    "demand_risk",
    "plan_comparison",
    "depot_whatif",
]


def _clear_derived_state() -> None:
    for key in _DERIVED_KEYS:
        st.session_state.pop(key, None)


def _clear_all_upload_state() -> None:
    st.session_state.pop("upload_signature", None)
    st.session_state.pop("instance", None)
    st.session_state.pop("parse_error", None)
    _clear_derived_state()


def _routes_to_vehicle_csv(route_stats: list[dict]) -> bytes:
    df = pd.DataFrame(route_stats)
    cols = [
        c
        for c in [
            "vehicle",
            "stops",
            "distance",
            "load",
            "capacity",
            "utilization_pct",
            "distance_share_pct",
            "sequence",
        ]
        if c in df.columns
    ]
    return df[cols].to_csv(index=False).encode("utf-8")


def _routes_to_stops_csv(instance: CVRPInstance, routes: list[list[int]]) -> bytes:
    rows = []
    id_to_idx = instance.id_to_index
    for v_idx, route in enumerate(routes, start=1):
        for pos, nid in enumerate(route):
            idx = id_to_idx[nid]
            rows.append(
                {
                    "vehicle": v_idx,
                    "sequence_order": pos,
                    "node_id": nid,
                    "is_depot": nid == instance.depot_id,
                    "x": float(instance.coords[idx, 0]),
                    "y": float(instance.coords[idx, 1]),
                    "demand": float(instance.demands[idx]),
                }
            )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar: Upload, Solver Settings, Optional Economic Assumptions
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🚚 CVRP Planner")
    st.caption(
        "Single-depot Capacitated Vehicle Routing Decision-Support System. "
        "Distance convention: TSPLIB `EUC_2D` integer Euclidean (`floor(d + 0.5)`)."
    )
    st.warning(
        "**Privacy notice:** Do not upload confidential, proprietary, or personal "
        "data to this public classroom application. Files are processed in memory "
        "only for your active session.",
        icon="⚠️",
    )

    uploaded = st.file_uploader(
        "Upload TSPLIB `.vrp` Instance",
        type=None,
        help="Accepts any compatible standard single-depot CVRP `.vrp` file regardless of filename.",
    )

    if uploaded is None:
        if "upload_signature" in st.session_state:
            _clear_all_upload_state()
    else:
        raw_bytes = uploaded.getvalue()
        sig = hashlib.sha256(uploaded.name.encode("utf-8") + b"::" + raw_bytes).hexdigest()
        if st.session_state.get("upload_signature") != sig:
            _clear_all_upload_state()
            st.session_state["upload_signature"] = sig
            try:
                st.session_state["instance"] = parse_vrp_bytes(raw_bytes, uploaded.name)
                st.session_state["parse_error"] = None
            except VRPParseError as exc:
                st.session_state["instance"] = None
                st.session_state["parse_error"] = str(exc)

    st.divider()
    st.subheader("Solver Settings (Benchmark Defaults)")

    engine_keys = list(ENGINE_LABELS.keys())
    default_eng_idx = engine_keys.index(DEFAULT_ENGINE) if DEFAULT_ENGINE in engine_keys else 0
    selected_engine = st.selectbox(
        "Optimization Engine",
        options=engine_keys,
        index=default_eng_idx,
        format_func=lambda k: ENGINE_LABELS[k],
        help="All engines are custom Python/NumPy heuristics. Default matches the benchmark winner.",
    )
    time_limit = st.slider(
        "Wall-Clock Time Limit (seconds)",
        min_value=1,
        max_value=30,
        value=30,
        step=1,
        help="Strict monotonic wall-clock cap (includes distance matrix, construction, and search). Maximum 30s.",
    )
    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1,
        help="Controls stochastic search reproducibility (benchmark default: 42).",
    )
    effort = st.selectbox(
        "Search Neighborhood Effort",
        options=["Fast", "Balanced", "Thorough"],
        index=1,
        help="Controls candidate neighbor list size and 2-opt* usage during local search.",
    )
    ref_value_input = st.number_input(
        "Optional Reference Value (reporting only)",
        min_value=0,
        max_value=10_000_000,
        value=0,
        step=1,
        help=(
            "Optional best-known distance for post-hoc deviation gauge and convergence chart only. "
            "Never passed to the solver. Leave at 0 if unknown."
        ),
    )
    reference_value: int | None = int(ref_value_input) if ref_value_input > 0 else None

    st.divider()
    with st.expander("Optional Cost & CO₂ Assumptions", expanded=False):
        currency_symbol = st.text_input("Currency Symbol", value="$", max_chars=4)
        fixed_cost_per_veh = st.number_input(
            "Fixed Cost per Vehicle",
            min_value=0.0,
            value=0.0,
            step=10.0,
            help="Optional fixed dispatch cost per vehicle used.",
        )
        cost_per_dist = st.number_input(
            "Variable Cost per Distance Unit",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.2f",
            help="Optional operating cost per unit of TSPLIB distance.",
        )
        co2_per_dist = st.number_input(
            "CO₂ per Distance Unit (kg)",
            min_value=0.0,
            value=0.0,
            step=0.05,
            format="%.3f",
            help="Optional carbon intensity per unit of TSPLIB distance.",
        )

    assumptions = CostAssumptions(
        fixed_cost_per_vehicle=float(fixed_cost_per_veh),
        cost_per_distance=float(cost_per_dist),
        co2_per_distance=float(co2_per_dist),
        currency_symbol=currency_symbol or "$",
    )

    st.divider()
    instance: CVRPInstance | None = st.session_state.get("instance")
    optimize_clicked = st.button(
        "🚀 Optimize",
        type="primary",
        width="stretch",
        disabled=(instance is None),
        help="Runs the selected custom solver from scratch on the uploaded instance.",
    )


# ---------------------------------------------------------------------------
# Main Header & Empty / Error States
# ---------------------------------------------------------------------------
st.title("Vehicle Routing Decision-Support System")

parse_error: str | None = st.session_state.get("parse_error")
if parse_error:
    st.error(f"**File Validation Error:** {parse_error}")
    st.info(
        "Please upload a valid plain-text TSPLIB CVRP `.vrp` file containing "
        "`DIMENSION`, `CAPACITY`, `EDGE_WEIGHT_TYPE: EUC_2D`, `NODE_COORD_SECTION`, "
        "`DEMAND_SECTION`, and `DEPOT_SECTION`."
    )
    st.stop()

if instance is None:
    st.info(
        "### Getting Started\n"
        "1. **Upload** any standard single-depot CVRP `.vrp` file in the left sidebar (any filename ending in `.vrp`).\n"
        "2. Review the **Solver Settings** (defaults match the 30-second benchmark mode, seed 42).\n"
        "3. Click **🚀 Optimize** to generate and independently verify a feasible routing plan.\n"
        "4. Explore interactive route maps, vehicle utilization, scenarios, cost-to-serve, fleet trade-offs, "
        "demand risk, external plan comparisons, depot relocation what-ifs, and automated management insights.\n\n"
        "*No local files are pre-loaded; all uploads stay in your session memory.*"
    )
    st.stop()

# Show parsed instance summary bar
with st.expander(
    f"📄 Loaded Instance: **{instance.name}** — {instance.num_customers:,} customers | "
    f"Capacity: {instance.capacity:g} | Total Demand: {instance.total_demand:,.0f} | "
    f"Vehicle Lower Bound: {instance.min_vehicles_lb}",
    expanded=("baseline_result" not in st.session_state),
):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers", f"{instance.num_customers:,}", help="Total nodes minus the single depot.")
    c2.metric("Vehicle Capacity", f"{instance.capacity:g}", help="Maximum load per homogeneous vehicle.")
    c3.metric("Total Demand", f"{instance.total_demand:,.0f}", help="Sum of all customer demands.")
    c4.metric(
        "Vehicle Lower Bound",
        f"{instance.min_vehicles_lb}",
        help="Ceiling of total demand divided by vehicle capacity.",
    )
    c5.metric(
        "Parse Time",
        f"{instance.parse_time:.3f} s",
        help="Input parsing time (excluded from optimization budget; performs no optimization).",
    )
    st.caption(
        f"Depot Node ID: `{instance.depot_id}` at "
        f"`({float(instance.coords[instance.depot_index, 0]):g}, {float(instance.coords[instance.depot_index, 1]):g})` | "
        f"Edge Weight Type: `{instance.edge_weight_type}` (TSPLIB integer Euclidean `floor(sqrt(dx²+dy²) + 0.5)`)"
        + (f" | Formatting detected: {', '.join(instance.formatting_notes)}" if instance.formatting_notes else "")
    )
    for w in instance.warnings:
        st.warning(w)

# Run baseline optimization ONLY when Optimize is clicked
if optimize_clicked:
    _clear_derived_state()
    with st.status(
        f"Running **{ENGINE_LABELS[selected_engine]}** (limit: {time_limit}s, seed: {int(seed)})...",
        expanded=True,
    ) as status_box:
        st.write("Computing TSPLIB `EUC_2D` integer distance matrix and constructing initial routes...")
        res = solve_cvrp(
            instance,
            time_limit=float(time_limit),
            seed=int(seed),
            effort=effort,
            engine=selected_engine,
        )
        st.write("Independently verifying customer coverage, capacities, depot legs, and integer distances...")
        val = validate_solution(
            instance,
            res.routes,
            reported_distance=res.total_distance,
        )
        st.session_state["baseline_result"] = res
        st.session_state["baseline_validation"] = val
        st.session_state["scenarios"] = {}
        status_box.update(
            label=(
                f"Optimization complete in {res.total_time:.2f}s — "
                f"Distance: {res.total_distance:,} | Vehicles: {res.vehicles_used} | "
                f"{'Feasible' if val.is_feasible else 'Check violations'}"
            ),
            state="complete" if val.is_feasible else "error",
            expanded=False,
        )

baseline_res: SolveResult | None = st.session_state.get("baseline_result")
baseline_val: ValidationResult | None = st.session_state.get("baseline_validation")

# ---------------------------------------------------------------------------
# 11 Manager-Friendly Tabs
# ---------------------------------------------------------------------------
(
    tab_overview,
    tab_map,
    tab_vehicles,
    tab_scenarios,
    tab_cts,
    tab_fleet,
    tab_risk,
    tab_compare,
    tab_depot,
    tab_insights,
    tab_help,
) = st.tabs(
    [
        "Overview",
        "Route Map",
        "Vehicle Details",
        "Scenarios",
        "Cost-to-Serve",
        "Fleet Trade-off",
        "Demand Risk",
        "Plan Comparison",
        "Depot What-if",
        "Management Insights",
        "Method & Help",
    ]
)

# Helper for tabs requiring a baseline solution
def _require_baseline() -> bool:
    if baseline_res is None or baseline_val is None:
        st.info(
            "Click **🚀 Optimize** in the left sidebar to compute and verify a baseline routing plan first."
        )
        return False
    return True


# ===========================================================================
# TAB 1: OVERVIEW
# ===========================================================================
with tab_overview:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption("**Label:** Current plan (heuristic solution; optimality is not claimed)")

        if baseline_val.is_feasible:
            st.success(
                f"**Independent Feasibility Check PASSED** — All {instance.num_customers:,} customers "
                f"visited exactly once, all route loads ≤ {instance.capacity:g}, all routes start & end "
                f"at Depot {instance.depot_id}, and recomputed TSPLIB integer distance "
                f"({baseline_val.recomputed_total_distance:,}) matches reported total exactly."
            )
        else:
            st.error("**Independent Feasibility Check FAILED** — Violations detected:")
            for v in baseline_val.violations:
                st.write(f"- {v}")

        stats = baseline_val.route_stats
        utils = [s["utilization_pct"] for s in stats] if stats else [0.0]
        avg_u, min_u, max_u = sum(utils) / len(utils), min(utils), max(utils)
        veh_gap = baseline_res.vehicles_used - baseline_res.lower_bound_vehicles

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Total Integer Distance",
            f"{baseline_res.total_distance:,}",
            delta=f"-{baseline_res.improvement_pct:.2f}% vs CW",
            delta_color="normal",
            help="Exact sum of TSPLIB EUC_2D integer edge distances across all routes (including depot legs).",
        )
        k2.metric(
            "Vehicles Used",
            f"{baseline_res.vehicles_used}",
            delta=f"+{veh_gap} vs LB ({baseline_res.lower_bound_vehicles})",
            delta_color="inverse" if veh_gap > 0 else "off",
            help="Number of nonempty vehicle routes compared with the capacity lower bound ceil(total_demand / capacity).",
        )
        k3.metric(
            "Optimization Time",
            f"{baseline_res.total_time:.2f} s",
            delta=f"Best @ {baseline_res.best_found_time:.2f} s",
            delta_color="off",
            help="Total monotonic wall-clock time including distance matrix, construction, and improvement search.",
        )
        k4.metric(
            "Feasibility Status",
            "Feasible" if baseline_val.is_feasible else "Infeasible",
            delta="Verified" if baseline_val.is_feasible else f"{len(baseline_val.violations)} issue(s)",
            delta_color="normal" if baseline_val.is_feasible else "inverse",
            help="Result of independent post-run validation sharing no code with the solver.",
        )

        u1, u2, u3, u4 = st.columns(4)
        u1.metric(
            "Avg Capacity Utilization",
            f"{avg_u:.1f}%",
            help="Mean route load divided by vehicle capacity across all active vehicles.",
        )
        u2.metric(
            "Min / Max Utilization",
            f"{min_u:.1f}% / {max_u:.1f}%",
            help="Lowest and highest vehicle capacity utilization in the current plan.",
        )
        u3.metric(
            "Clarke-Wright Baseline",
            f"{baseline_res.constructive_distance:,}",
            delta=f"Saved {baseline_res.constructive_distance - baseline_res.total_distance:,}",
            help="Initial feasible solution from parallel Clarke-Wright Savings before metaheuristic search.",
        )
        econ = evaluate_plan_economics(baseline_res.total_distance, baseline_res.vehicles_used, assumptions)
        if assumptions.has_cost_model:
            u4.metric(
                "Estimated Total Cost",
                f"{assumptions.currency_symbol}{econ['total_cost']:,.2f}",
                delta=(
                    f"{econ['co2_emissions']:,.1f} {assumptions.co2_unit} CO₂"
                    if assumptions.has_co2_model
                    else None
                ),
                delta_color="off",
                help="Estimate based on sidebar fixed vehicle cost and per-distance variable cost assumptions.",
            )
        else:
            u4.metric(
                "Engine & Seed",
                baseline_res.engine,
                delta=f"Seed {baseline_res.seed}",
                delta_color="off",
                help="Custom solver engine and random seed used for this run.",
            )

        st.divider()
        col_conv, col_gauge = st.columns([2, 1] if reference_value else [1, 0.001])
        with col_conv:
            fig_conv = build_convergence_chart(
                baseline_res.convergence_history,
                constructive_distance=baseline_res.constructive_distance,
                first_feasible_distance=baseline_res.first_feasible_distance,
                reference_value=reference_value,
            )
            st.plotly_chart(fig_conv, width="stretch")
        if reference_value:
            with col_gauge:
                fig_g = build_deviation_gauge(
                    baseline_res.total_distance,
                    reference_value,
                    title="Deviation vs. Reference (%)",
                )
                st.plotly_chart(fig_g, width="stretch")
                st.caption(
                    f"Reference value `{reference_value:,}` is a best-known benchmark (not a proven optimum), "
                    "used for reporting only."
                )

        with st.expander("Detailed Timing Breakdown (Monotonic Wall-Clock)"):
            t_df = pd.DataFrame(
                [
                    {"Phase": "Input Parsing (excluded from budget)", "Seconds": round(instance.parse_time, 4)},
                    {"Phase": "Distance Matrix & Neighbor Preprocessing", "Seconds": baseline_res.dist_matrix_time},
                    {"Phase": "Clarke-Wright Construction", "Seconds": baseline_res.construction_time},
                    {"Phase": "Metaheuristic Improvement", "Seconds": baseline_res.improvement_time},
                    {"Phase": "Total Optimization Wall-Clock Time (≤ 30s)", "Seconds": baseline_res.total_time},
                    {"Phase": "Best Feasible Solution Obtained At", "Seconds": baseline_res.best_found_time},
                ]
            )
            st.dataframe(t_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 2: ROUTE MAP
# ===========================================================================
with tab_map:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption("**Label:** Current plan — Interactive spatial layout using supplied coordinates.")

        all_vehs = list(range(1, len(baseline_res.routes) + 1))
        mc1, mc2, mc3, mc4 = st.columns([2, 1.5, 1, 1])
        with mc1:
            sel_vehs = st.multiselect(
                "Visible Vehicles (clear to hide all, default shows all)",
                options=all_vehs,
                default=all_vehs,
                format_func=lambda v: f"Vehicle {v}",
            )
        with mc2:
            hl_choice = st.selectbox(
                "Highlight Single Vehicle",
                options=[None] + all_vehs,
                format_func=lambda v: "None (all equal)" if v is None else f"Vehicle {v}",
            )
        with mc3:
            show_lines = st.checkbox("Show Route Lines", value=True)
            show_order = st.checkbox("Show Visit Order", value=False)
        with mc4:
            show_heatmap = st.checkbox(
                "Demand-Density Heatmap",
                value=False,
                help="Overlays a 2D demand-weighted density contour layer.",
            )

        if not sel_vehs:
            st.info("No vehicles selected. Select one or more vehicles above to display routes.")
        else:
            fig_map = build_route_map(
                instance,
                baseline_res.routes,
                selected_vehicles=sel_vehs,
                highlight_vehicle=hl_choice,
                show_lines=show_lines,
                show_visit_order=show_order,
                show_demand_heatmap=show_heatmap,
                title=f"Current Plan — {len(sel_vehs)} of {len(all_vehs)} Vehicle Routes",
            )
            st.plotly_chart(fig_map, width="stretch")


# ===========================================================================
# TAB 3: VEHICLE DETAILS
# ===========================================================================
with tab_vehicles:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption("**Label:** Current plan — Vehicle-wise KPIs, route flags, and in-memory CSV exports.")

        fc1, fc2 = st.columns(2)
        underutil_thresh = fc1.slider(
            "Under-Utilization Flag Threshold (%)",
            min_value=30,
            max_value=95,
            value=70,
            step=5,
            help="Routes below this capacity utilization percentage are flagged.",
        )
        long_mult = fc2.slider(
            "Unusually Long Route Multiplier (× Mean Distance)",
            min_value=1.10,
            max_value=2.00,
            value=1.35,
            step=0.05,
            help="Routes exceeding this multiple of the average route distance are flagged.",
        )

        stats_df = pd.DataFrame(baseline_val.route_stats)
        if stats_df.empty:
            st.info("No route statistics available.")
        else:
            mean_d = float(stats_df["distance"].mean())
            long_cut = mean_d * long_mult
            flags = []
            for _, row in stats_df.iterrows():
                f_list = []
                if row["utilization_pct"] < underutil_thresh:
                    f_list.append("Under-utilized")
                if row["distance"] > long_cut:
                    f_list.append("Unusually long")
                flags.append(", ".join(f_list) if f_list else "Normal")
            stats_df["flag"] = flags

            display_df = stats_df[
                [
                    "vehicle",
                    "stops",
                    "distance",
                    "distance_share_pct",
                    "load",
                    "capacity",
                    "utilization_pct",
                    "flag",
                    "sequence",
                ]
            ].rename(
                columns={
                    "vehicle": "Vehicle",
                    "stops": "Stops",
                    "distance": "Distance",
                    "distance_share_pct": "Share of Distance (%)",
                    "load": "Load",
                    "capacity": "Capacity",
                    "utilization_pct": "Utilization (%)",
                    "flag": "Operational Flag",
                    "sequence": "Visit Sequence (Node IDs)",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Download Vehicle Summary CSV",
                data=_routes_to_vehicle_csv(baseline_val.route_stats),
                file_name=f"{instance.name}_vehicle_summary.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                "⬇️ Download Stop-by-Stop Schedule CSV",
                data=_routes_to_stops_csv(instance, baseline_res.routes),
                file_name=f"{instance.name}_route_stops.csv",
                mime="text/csv",
                width="stretch",
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(
                    build_distance_bar_chart(baseline_val.route_stats, long_multiplier=long_mult),
                    width="stretch",
                )
            with ch2:
                st.plotly_chart(
                    build_utilization_bar_chart(baseline_val.route_stats, underutil_threshold=float(underutil_thresh)),
                    width="stretch",
                )


# ===========================================================================
# TAB 4: SCENARIOS
# ===========================================================================
with tab_scenarios:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Hypothetical scenario — Re-optimizes with the same engine, time limit, "
            "and seed policy. A no-change scenario reproduces the baseline exactly."
        )

        with st.form("scenario_form"):
            sc_name = st.text_input(
                "Scenario Name",
                value=f"Scenario {len(st.session_state.get('scenarios', {})) + 1}",
            )
            s1, s2, s3 = st.columns(3)
            sc_cap = s1.number_input(
                "Vehicle Capacity",
                min_value=1.0,
                value=float(instance.capacity),
                step=5.0,
            )
            sc_demand_pct = s2.slider(
                "Uniform Demand Change (%)",
                min_value=-50,
                max_value=100,
                value=0,
                step=5,
            )
            sc_fleet_limit = s3.number_input(
                "Fleet Limit (0 = unrestricted)",
                min_value=0,
                max_value=500,
                value=0,
                step=1,
            )

            s4, s5 = st.columns(2)
            sc_max_dist = s4.number_input(
                "Max Route Length (0 = unrestricted)",
                min_value=0,
                max_value=1_000_000,
                value=0,
                step=50,
            )
            all_cust_ids = [instance.node_ids[i] for i in instance.customer_indices]
            sc_excluded = s5.multiselect(
                "Excluded Customers (optional)",
                options=all_cust_ids,
                default=[],
            )
            st.caption(f"Estimated runtime: up to **{time_limit}s** (same solver settings as baseline).")
            run_scen = st.form_submit_button("▶️ Run & Save Scenario", type="primary")

        if run_scen:
            name_clean = sc_name.strip() or f"Scenario {len(st.session_state.get('scenarios', {})) + 1}"
            eff_fleet = int(sc_fleet_limit) if sc_fleet_limit > 0 else None
            eff_max_d = float(sc_max_dist) if sc_max_dist > 0 else None
            try:
                scen_inst = build_scenario_instance(
                    instance,
                    capacity=float(sc_cap),
                    demand_scale_pct=float(sc_demand_pct),
                    excluded_customer_ids=set(sc_excluded),
                )
                with st.spinner(f"Optimizing hypothetical scenario '{name_clean}'..."):
                    scen_res = solve_cvrp(
                        scen_inst,
                        time_limit=float(time_limit),
                        seed=int(seed),
                        effort=effort,
                        max_vehicles=eff_fleet,
                        max_route_distance=eff_max_d,
                        engine=selected_engine,
                    )
                    scen_val = (
                        ValidationResult(is_feasible=False, violations=[scen_res.status_message])
                        if scen_res.proven_infeasible
                        else validate_solution(
                            scen_inst,
                            scen_res.routes,
                            reported_distance=scen_res.total_distance,
                            max_vehicles=eff_fleet,
                            max_route_distance=eff_max_d,
                        )
                    )
                st.session_state.setdefault("scenarios", {})[name_clean] = {
                    "instance": scen_inst,
                    "result": scen_res,
                    "validation": scen_val,
                    "params": {
                        "capacity": float(sc_cap),
                        "demand_pct": float(sc_demand_pct),
                        "fleet_limit": eff_fleet,
                        "max_route_distance": eff_max_d,
                        "excluded_count": len(sc_excluded),
                    },
                }
                if scen_res.proven_infeasible:
                    st.error(f"**{name_clean} — Proven Infeasible:** {scen_res.status_message}")
                elif not scen_val.is_feasible:
                    st.warning(
                        f"**{name_clean} — No Feasible Solution Found Within Time Limit** "
                        f"(not proof of infeasibility): {'; '.join(scen_val.violations)}"
                    )
                else:
                    st.success(
                        f"**{name_clean}** saved: Distance {scen_res.total_distance:,}, "
                        f"Vehicles {scen_res.vehicles_used}, Feasible: Yes."
                    )
            except VRPParseError as exc:
                st.error(f"**Scenario Proven Infeasible / Invalid:** {exc}")

        scenarios: dict[str, dict] = st.session_state.get("scenarios", {})
        if not scenarios:
            st.info("No saved scenarios yet. Configure levers above and click **Run & Save Scenario**.")
        else:
            base_econ = evaluate_plan_economics(baseline_res.total_distance, baseline_res.vehicles_used, assumptions)
            rows = [
                {
                    "Scenario": "Baseline (Current plan)",
                    "Status": "Feasible" if baseline_val.is_feasible else "Infeasible",
                    "Distance": baseline_res.total_distance,
                    "Dist Δ": 0,
                    "Dist Δ (%)": 0.0,
                    "Vehicles": baseline_res.vehicles_used,
                    "Veh Δ": 0,
                    "Est. Cost": base_econ["total_cost"] if assumptions.has_cost_model else None,
                    "Est. CO₂": base_econ["co2_emissions"] if assumptions.has_co2_model else None,
                    "Time (s)": baseline_res.total_time,
                }
            ]
            for s_name, s_data in scenarios.items():
                sr: SolveResult = s_data["result"]
                sv: ValidationResult = s_data["validation"]
                ok = sv.is_feasible and not sr.proven_infeasible
                d_val = sr.total_distance if ok else None
                d_diff = (sr.total_distance - baseline_res.total_distance) if ok else None
                d_pct = (
                    round(d_diff / baseline_res.total_distance * 100.0, 2)
                    if (ok and baseline_res.total_distance > 0 and d_diff is not None)
                    else None
                )
                se = evaluate_plan_economics(sr.total_distance, sr.vehicles_used, assumptions) if ok else {}
                rows.append(
                    {
                        "Scenario": s_name,
                        "Status": (
                            "Feasible"
                            if ok
                            else ("Proven Infeasible" if sr.proven_infeasible else "Not Found in Time Limit")
                        ),
                        "Distance": d_val,
                        "Dist Δ": d_diff,
                        "Dist Δ (%)": d_pct,
                        "Vehicles": sr.vehicles_used if ok else None,
                        "Veh Δ": (sr.vehicles_used - baseline_res.vehicles_used) if ok else None,
                        "Est. Cost": se.get("total_cost") if (ok and assumptions.has_cost_model) else None,
                        "Est. CO₂": se.get("co2_emissions") if (ok and assumptions.has_co2_model) else None,
                        "Time (s)": sr.total_time,
                    }
                )
            comp_df = pd.DataFrame(rows)
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.plotly_chart(build_scenario_comparison_chart(comp_df), width="stretch")

            view_scen = st.selectbox("Inspect Saved Scenario Map", options=list(scenarios.keys()))
            if view_scen:
                sd = scenarios[view_scen]
                if sd["validation"].is_feasible and not sd["result"].proven_infeasible:
                    st.plotly_chart(
                        build_route_map(
                            sd["instance"],
                            sd["result"].routes,
                            title=f"Hypothetical Scenario Map: {view_scen}",
                            height=500,
                        ),
                        width="stretch",
                    )
                else:
                    st.warning(f"Scenario '{view_scen}' has no feasible routes to map.")


# ===========================================================================
# TAB 5: COST-TO-SERVE
# ===========================================================================
with tab_cts:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Estimate — Marginal customer removal saving `d(prev, i) + d(i, next) − d(prev, next)` "
            "computed with all other routes and visit sequences held fixed."
        )
        st.info("Estimated runtime: **< 1 second** (exact vectorized calculation on current routes).")

        if st.button("▶️ Run Cost-to-Serve Analysis", key="btn_cts"):
            st.session_state["cost_to_serve_df"] = compute_cost_to_serve(
                instance, baseline_res.routes, assumptions=assumptions
            )

        cts_df: pd.DataFrame | None = st.session_state.get("cost_to_serve_df")
        if cts_df is None:
            st.info("Click **Run Cost-to-Serve Analysis** above to evaluate marginal customer routing costs.")
        elif cts_df.empty:
            st.info("No customer stops available for cost-to-serve analysis.")
        else:
            top_n = st.slider("Top Customers to Chart", min_value=5, max_value=min(50, len(cts_df)), value=min(20, len(cts_df)))
            st.plotly_chart(build_cost_to_serve_chart(cts_df, top_n=top_n), width="stretch")
            st.plotly_chart(build_cost_to_serve_map(instance, cts_df), width="stretch")
            st.dataframe(cts_df, width="stretch", hide_index=True)

            st.subheader("One-Click Exclusion Scenario")
            excl_k = st.slider("Exclude Top-K Highest Cost-to-Serve Customers", min_value=1, max_value=min(20, len(cts_df) - 1), value=min(5, max(1, len(cts_df) - 1)))
            excl_ids = [int(n) for n in cts_df.head(excl_k)["node_id"].tolist()]
            st.write(f"Selected customers to exclude: `{excl_ids}` (estimated runtime: up to {min(15, time_limit)}s)")
            if st.button("⚡ Create & Optimize Exclusion Scenario", key="btn_cts_excl"):
                try:
                    scen_inst = build_scenario_instance(
                        instance,
                        capacity=instance.capacity,
                        excluded_customer_ids=set(excl_ids),
                    )
                    with st.spinner("Re-optimizing exclusion scenario..."):
                        scen_res = solve_cvrp(
                            scen_inst,
                            time_limit=float(min(15, time_limit)),
                            seed=int(seed),
                            effort=effort,
                            engine=selected_engine,
                        )
                        scen_val = validate_solution(
                            scen_inst, scen_res.routes, reported_distance=scen_res.total_distance
                        )
                    s_label = f"Exclude Top-{excl_k} Cost-to-Serve"
                    st.session_state.setdefault("scenarios", {})[s_label] = {
                        "instance": scen_inst,
                        "result": scen_res,
                        "validation": scen_val,
                        "params": {"excluded_ids": excl_ids},
                    }
                    d_diff = scen_res.total_distance - baseline_res.total_distance
                    st.success(
                        f"Saved **{s_label}** to Scenarios tab: Distance **{scen_res.total_distance:,}** "
                        f"({d_diff:+,} vs. baseline), Vehicles: {scen_res.vehicles_used}, "
                        f"Feasible: {'Yes' if scen_val.is_feasible else 'No'}."
                    )
                except VRPParseError as exc:
                    st.error(str(exc))


# ===========================================================================
# TAB 6: FLEET TRADE-OFF
# ===========================================================================
with tab_fleet:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Estimate (Approximate trade-off curve) — Re-solves across a range of fleet "
            "limits using a short per-point time budget."
        )
        lb = instance.min_vehicles_lb
        ft1, ft2, ft3 = st.columns(3)
        ft_min = ft1.number_input("Min Fleet Limit", min_value=max(1, lb - 1), max_value=lb + 20, value=lb, step=1)
        ft_max = ft2.number_input("Max Fleet Limit", min_value=int(ft_min), max_value=int(ft_min) + 10, value=min(int(ft_min) + 4, lb + 5), step=1)
        ft_per_pt = ft3.slider("Time Limit per Point (s)", min_value=2, max_value=10, value=5, step=1)

        n_pts = int(ft_max) - int(ft_min) + 1
        est_sec = n_pts * int(ft_per_pt)
        st.info(f"Estimated runtime: **~{est_sec} seconds** ({n_pts} fleet points × {ft_per_pt}s each).")

        if st.button("▶️ Run Fleet Trade-off Sweep", key="btn_fleet"):
            with st.spinner(f"Running approximate fleet sweep ({n_pts} points, ~{est_sec}s)..."):
                st.session_state["fleet_tradeoff"] = run_fleet_tradeoff(
                    instance,
                    min_fleet=int(ft_min),
                    max_fleet=int(ft_max),
                    per_point_time_limit=float(ft_per_pt),
                    seed=int(seed),
                    engine=selected_engine,
                    effort=effort,
                    assumptions=assumptions,
                )

        ft_res: dict | None = st.session_state.get("fleet_tradeoff")
        if ft_res is None:
            st.info("Configure the fleet range above and click **Run Fleet Trade-off Sweep**.")
        else:
            ft_df: pd.DataFrame = ft_res["table"]
            if ft_df[ft_df["feasible"]].empty:
                st.warning("No feasible solutions found across the selected fleet limits within the per-point budget.")
            else:
                st.plotly_chart(
                    build_fleet_tradeoff_chart(
                        ft_df,
                        best_cost_fleet=ft_res.get("best_cost_fleet"),
                        currency=assumptions.currency_symbol,
                    ),
                    width="stretch",
                )
            st.dataframe(ft_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 7: DEMAND RISK
# ===========================================================================
with tab_risk:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Estimate — Vectorized Monte Carlo simulation on the fixed baseline routes "
            "with normal demand perturbations truncated at zero."
        )
        dr1, dr2, dr3 = st.columns(3)
        cv_pct = dr1.slider("Demand Variation (CV %)", min_value=0.0, max_value=50.0, value=15.0, step=1.0)
        mc_runs = dr2.number_input("Monte Carlo Runs", min_value=100, max_value=10000, value=1000, step=100)
        mc_seed = dr3.number_input("Simulation Seed", min_value=0, max_value=999999, value=42, step=1)
        st.info("Estimated runtime: **< 1 second** (vectorized NumPy simulation).")

        if st.button("▶️ Run Demand Risk Simulation", key="btn_risk"):
            st.session_state["demand_risk"] = run_demand_risk_mc(
                instance,
                baseline_res.routes,
                cv_pct=float(cv_pct),
                n_runs=int(mc_runs),
                seed=int(mc_seed),
            )

        dr_res: dict | None = st.session_state.get("demand_risk")
        if dr_res is None:
            st.info("Click **Run Demand Risk Simulation** above to assess route overflow risk.")
        else:
            rk1, rk2, rk3 = st.columns(3)
            rk1.metric(
                "Plan Overflow Probability",
                f"{dr_res['plan_overflow_prob_pct']:.2f}%",
                help="Probability that at least one vehicle exceeds capacity in a simulated realization.",
            )
            rk2.metric(
                "Expected Total Excess Load",
                f"{dr_res['expected_total_excess']:.2f}",
                help="Mean total overflow units across all vehicles per simulated realization.",
            )
            risk_tbl: pd.DataFrame = dr_res["route_risk_table"]
            risky_cnt = int((risk_tbl["overflow_prob_pct"] > 5.0).sum()) if not risk_tbl.empty else 0
            rk3.metric(
                "Routes with >5% Overflow Risk",
                f"{risky_cnt}",
                help="Number of routes exceeding 5% simulated capacity overflow probability.",
            )
            if not risk_tbl.empty:
                st.plotly_chart(build_demand_risk_chart(risk_tbl), width="stretch")
                st.dataframe(risk_tbl, width="stretch", hide_index=True)

            st.subheader("One-Click Safety-Buffer Scenario")
            buf_pct = st.slider(
                "Capacity Safety Buffer (%)",
                min_value=2,
                max_value=30,
                value=10,
                step=1,
                help="Plans with reduced effective capacity = Capacity × (1 − buffer%).",
            )
            eff_cap = round(instance.capacity * (1.0 - buf_pct / 100.0), 4)
            st.write(
                f"Effective planning capacity: **{eff_cap:g}** (vs. nominal {instance.capacity:g}). "
                f"Estimated runtime: up to {min(15, time_limit)}s."
            )
            if st.button("🛡️ Create & Optimize Safety-Buffer Scenario", key="btn_buf_scen"):
                try:
                    buf_inst = build_scenario_instance(instance, capacity=eff_cap)
                    with st.spinner("Optimizing safety-buffer scenario..."):
                        buf_res = solve_cvrp(
                            buf_inst,
                            time_limit=float(min(15, time_limit)),
                            seed=int(seed),
                            effort=effort,
                            engine=selected_engine,
                        )
                        buf_val = validate_solution(
                            buf_inst, buf_res.routes, reported_distance=buf_res.total_distance
                        )
                    b_name = f"Safety Buffer ({buf_pct}%)"
                    st.session_state.setdefault("scenarios", {})[b_name] = {
                        "instance": buf_inst,
                        "result": buf_res,
                        "validation": buf_val,
                        "params": {"capacity": eff_cap, "buffer_pct": buf_pct},
                    }
                    st.success(
                        f"Saved **{b_name}** to Scenarios tab: Distance **{buf_res.total_distance:,}**, "
                        f"Vehicles: {buf_res.vehicles_used}, Feasible: {'Yes' if buf_val.is_feasible else 'No'}."
                    )
                except VRPParseError as exc:
                    st.error(f"Safety-buffer scenario is proven infeasible: {exc}")


# ===========================================================================
# TAB 8: PLAN COMPARISON
# ===========================================================================
with tab_compare:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Current plan comparison — Upload an existing routing plan (`.sol` CVRPLIB format "
            "or `.csv` of node IDs). Validated directly by the independent checker without repairing."
        )
        pc1, pc2 = st.columns([2, 1])
        ext_file = pc1.file_uploader(
            "Upload Existing Plan (`.sol` or `.csv`)",
            type=["sol", "csv"],
            key="ext_plan_uploader",
        )
        id_conv = pc2.selectbox(
            "Node ID Convention",
            options=["auto", "original", "cvrplib_offset"],
            format_func=lambda c: {
                "auto": "Auto-detect",
                "original": "Original TSPLIB Node IDs",
                "cvrplib_offset": "CVRPLIB Offset (1..N → +1)",
            }[c],
        )

        if ext_file is not None and st.button("▶️ Validate & Compare Plan", key="btn_compare"):
            try:
                st.session_state["plan_comparison"] = parse_external_plan(
                    ext_file.getvalue(),
                    ext_file.name,
                    instance,
                    id_convention=id_conv,
                )
            except PlanParseError as exc:
                st.error(f"**Plan Parse Error:** {exc}")

        pc_res: dict | None = st.session_state.get("plan_comparison")
        if pc_res is None:
            st.info("Upload a `.sol` or `.csv` routing plan and click **Validate & Compare Plan**.")
        else:
            ext_val: ValidationResult = pc_res["validation"]
            st.write(
                f"**Uploaded Plan:** `{pc_res['filename']}` | Convention applied: `{pc_res['detected_convention']}` | "
                f"Checker Status: **{'FEASIBLE' if ext_val.is_feasible else 'INFEASIBLE'}**"
            )
            if not ext_val.is_feasible:
                st.error("External plan failed independent validation (shown un-repaired):")
                for v in ext_val.violations:
                    st.write(f"- {v}")

            ext_dist = ext_val.recomputed_total_distance
            dist_saving = ext_dist - baseline_res.total_distance
            veh_saving = pc_res["vehicles_used"] - baseline_res.vehicles_used
            ext_econ = evaluate_plan_economics(ext_dist, pc_res["vehicles_used"], assumptions)
            opt_econ = evaluate_plan_economics(baseline_res.total_distance, baseline_res.vehicles_used, assumptions)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("External Plan Distance", f"{ext_dist:,}", help="Recomputed independently from TSPLIB coordinates.")
            m2.metric("Distance Saving", f"{dist_saving:+,}", delta=f"{(dist_saving / ext_dist * 100.0):+.2f}%" if ext_dist > 0 else None)
            m3.metric("Vehicle Saving", f"{veh_saving:+d}", delta=f"{pc_res['vehicles_used']} → {baseline_res.vehicles_used}")
            if assumptions.has_cost_model:
                c_save = ext_econ["total_cost"] - opt_econ["total_cost"]
                m4.metric("Est. Cost Saving", f"{assumptions.currency_symbol}{c_save:+,.2f}")
            elif assumptions.has_co2_model:
                co2_save = ext_econ["co2_emissions"] - opt_econ["co2_emissions"]
                m4.metric("Est. CO₂ Saving", f"{co2_save:+,.1f} {assumptions.co2_unit}")
            else:
                m4.metric("External Plan Valid", "Yes" if ext_val.is_feasible else "No")

            st.plotly_chart(
                build_plan_comparison_waterfall(ext_dist, baseline_res.total_distance),
                width="stretch",
            )

            mp1, mp2 = st.columns(2)
            with mp1:
                valid_ext_routes = [
                    r for r in pc_res["routes"]
                    if len(r) >= 3 and all(nid in instance.id_to_index for nid in r)
                ]
                if valid_ext_routes:
                    st.plotly_chart(
                        build_route_map(instance, valid_ext_routes, title="Uploaded External Plan", height=460),
                        width="stretch",
                    )
                else:
                    st.info("Uploaded plan contains invalid node IDs and cannot be mapped.")
            with mp2:
                st.plotly_chart(
                    build_route_map(instance, baseline_res.routes, title="Optimized Current Plan", height=460),
                    width="stretch",
                )


# ===========================================================================
# TAB 9: DEPOT WHAT-IF
# ===========================================================================
with tab_depot:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "**Label:** Hypothetical scenario — Evaluates relocating the depot to custom coordinates, "
            "the demand-weighted centroid, or the Weiszfeld geometric median."
        )
        sugg = compute_depot_suggestions(instance)
        ds1, ds2, ds3 = st.columns(3)
        ds1.metric("Current Depot", f"({sugg['current_depot'][0]:g}, {sugg['current_depot'][1]:g})")
        ds2.metric(
            "Demand-Weighted Centroid",
            f"({sugg['demand_weighted_centroid'][0]:g}, {sugg['demand_weighted_centroid'][1]:g})",
            help="Center of mass of customer coordinates weighted by demand.",
        )
        ds3.metric(
            "Weiszfeld Geometric Median",
            f"({sugg['weiszfeld_geometric_median'][0]:g}, {sugg['weiszfeld_geometric_median'][1]:g})",
            help="Point minimizing total demand-weighted Euclidean distance to customers.",
        )

        preset = st.radio(
            "Choose Candidate Depot Location",
            options=["Demand-Weighted Centroid", "Weiszfeld Geometric Median", "Custom Coordinates"],
            horizontal=True,
        )
        if preset == "Demand-Weighted Centroid":
            cand_x, cand_y = sugg["demand_weighted_centroid"]
        elif preset == "Weiszfeld Geometric Median":
            cand_x, cand_y = sugg["weiszfeld_geometric_median"]
        else:
            cx1, cx2 = st.columns(2)
            cand_x = cx1.number_input("Candidate Depot X", value=float(sugg["current_depot"][0]))
            cand_y = cx2.number_input("Candidate Depot Y", value=float(sugg["current_depot"][1]))

        dw_time = st.slider("What-If Optimization Time Limit (s)", min_value=2, max_value=30, value=min(10, int(time_limit)))
        st.info(f"Estimated runtime: **~{dw_time} seconds**.")

        if st.button("▶️ Re-Optimize with Candidate Depot", key="btn_depot"):
            with st.spinner(f"Re-optimizing with depot at ({cand_x:g}, {cand_y:g})..."):
                st.session_state["depot_whatif"] = run_depot_whatif(
                    instance,
                    new_depot_coords=(float(cand_x), float(cand_y)),
                    time_limit=float(dw_time),
                    seed=int(seed),
                    engine=selected_engine,
                    effort=effort,
                )

        dw_res: dict | None = st.session_state.get("depot_whatif")
        if dw_res is None:
            st.info("Select a candidate depot location above and click **Re-Optimize with Candidate Depot**.")
        else:
            d_res: SolveResult = dw_res["result"]
            d_val: ValidationResult = dw_res["validation"]
            diff = d_res.total_distance - baseline_res.total_distance
            pct = (diff / baseline_res.total_distance * 100.0) if baseline_res.total_distance > 0 else 0.0
            dm1, dm2, dm3 = st.columns(3)
            dm1.metric("Hypothetical Distance", f"{d_res.total_distance:,}", delta=f"{diff:+,} ({pct:+.2f}%)", delta_color="inverse")
            dm2.metric("Hypothetical Vehicles", f"{d_res.vehicles_used}", delta=f"{d_res.vehicles_used - baseline_res.vehicles_used:+d}", delta_color="inverse")
            dm3.metric("Checker Status", "Feasible" if d_val.is_feasible else "Infeasible")

            b1, b2 = st.columns(2)
            with b1:
                st.plotly_chart(
                    build_route_map(instance, baseline_res.routes, title="Before: Current Depot", height=460),
                    width="stretch",
                )
            with b2:
                st.plotly_chart(
                    build_route_map(
                        dw_res["scenario_instance"],
                        d_res.routes,
                        title=f"After: Depot at ({dw_res['new_depot_coords'][0]:g}, {dw_res['new_depot_coords'][1]:g})",
                        height=460,
                    ),
                    width="stretch",
                )


# ===========================================================================
# TAB 10: MANAGEMENT INSIGHTS
# ===========================================================================
with tab_insights:
    if _require_baseline():
        assert baseline_res is not None and baseline_val is not None
        st.caption(
            "Automatically synthesized in plain English from the actual results in this session. "
            "**Disclaimer:** Estimates and hypothetical scenarios are decision-support indicators, "
            "not guaranteed operational outcomes."
        )
        insights = generate_management_insights(
            instance=instance,
            baseline_res=baseline_res,
            baseline_val=baseline_val,
            assumptions=assumptions,
            reference_value=reference_value,
            scenarios=st.session_state.get("scenarios"),
            cost_to_serve_df=st.session_state.get("cost_to_serve_df"),
            fleet_tradeoff=st.session_state.get("fleet_tradeoff"),
            demand_risk=st.session_state.get("demand_risk"),
            plan_comparison=st.session_state.get("plan_comparison"),
            depot_whatif=st.session_state.get("depot_whatif"),
        )
        for item in insights:
            st.markdown(f"#### {item['category']}  \n`{item['tag']}`")
            st.write(item["text"])
            st.divider()


# ===========================================================================
# TAB 11: METHOD & HELP
# ===========================================================================
with tab_help:
    st.subheader("Quick Managerial How-To Guide")
    st.markdown(
        """
1. **Upload** any standard TSPLIB `.vrp` file in the sidebar (no local files are read).
2. **Optimize** using the default 30-second benchmark mode (seed 42) or adjust solver settings as needed.
3. **Inspect** the **Overview**, **Route Map**, and **Vehicle Details** tabs to verify feasibility, distance, utilization, and route balance.
4. **Explore What-Ifs** on demand in **Scenarios**, **Cost-to-Serve**, **Fleet Trade-off**, **Demand Risk**, **Plan Comparison**, and **Depot What-if**.
5. **Review** the automated plain-English summary in **Management Insights** and download CSV schedules from **Vehicle Details**.
"""
    )

    st.subheader("Distance Convention & Independent Verification")
    st.markdown(
        """
- **TSPLIB `EUC_2D` Convention:** Every edge distance between nodes $i$ and $j$ is computed as
  $$d_{ij} = \\lfloor \\sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \\rfloor$$
  and summed as exact integers across all edges including both depot legs.
- **Independent Checker:** After every optimization or external plan import, a separate validator
  (`vrp_validator.py`) that shares no solver code recomputes every distance directly from the original
  coordinates and verifies customer coverage, single visits, depot start/end, non-empty routes,
  capacity limits, and exact distance matching.
"""
    )

    st.subheader("Custom Heuristic Engines & Mandatory Compliance")
    st.markdown(
        """
Per `MANDATORY_PROJECT_REQUIREMENTS.md` Section 3, **no ready-made routing solvers** (such as PyVRP,
OR-Tools, Gurobi, or CPLEX) are used. All routing engines are implemented from scratch in Python and NumPy:

- **Clarke-Wright Savings (`clarke_wright`):** Parallel savings constructive heuristic used as both the baseline and guaranteed feasible fallback.
- **Custom SISR-SA (`sisr_sa`):** Slack Induction by String Removals (adjacent string and split-string ruin, blink-rate greedy recreate) combined with Simulated Annealing acceptance and Variable Neighborhood Descent (VND) polishing.
- **Custom ILS-VND (`ils_vnd`):** Iterated Local Search combining intra-route 2-opt/Or-opt, inter-route Relocate/Swap/2-opt*, and radial ruin-and-recreate perturbation.
"""
    )

    st.subheader("Limitations & Assumptions")
    st.markdown(
        """
- All plans are **heuristic solutions** produced within a 30-second wall-clock limit; **optimality is never claimed**.
- Failure to find a feasible solution under tight scenario constraints (e.g. fleet limit or max route length) within the time limit is **not proof of infeasibility** unless proven upfront (e.g. fleet limit < capacity lower bound, or a customer demand > capacity).
- Cost-to-serve savings, fleet trade-off curves, and Monte Carlo demand-risk metrics are **estimates** under stated assumptions, not guaranteed operational outcomes.
"""
    )
