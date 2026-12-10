"""Comprehensive automated test suite for the CVRP Decision-Support System.

Covers parser facts, all invalid-file edge cases (in memory), arbitrary filenames,
30-second feasibility on supplied instances, independent checker corruption detection,
baseline reproduction by no-change scenarios, modified-instance sensitivity, all
advanced managerial analyses (including edge cases), and session isolation.
"""

from __future__ import annotations

import pathlib
import pytest

from vrp_analytics import (
    CostAssumptions,
    PlanParseError,
    compute_cost_to_serve,
    compute_depot_suggestions,
    generate_management_insights,
    parse_external_plan,
    run_demand_risk_mc,
    run_depot_whatif,
    run_fleet_tradeoff,
)
from vrp_parser import VRPParseError, build_scenario_instance, parse_vrp_bytes
from vrp_solver import DEFAULT_ENGINE, solve_cvrp
from vrp_validator import validate_solution


ROOT = pathlib.Path(__file__).resolve().parent.parent

VALID_MINI_VRP = """\
NAME : MiniTest
TYPE : CVRP
DIMENSION : 6
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 20
NODE_COORD_SECTION
1\t0\t0
2\t10\t0
3\t10\t10
4\t0\t10
5\t-10\t0
6\t-10\t10
DEMAND_SECTION
1 0
2 8
3 7
4 6
5 9
6 5
DEPOT_SECTION
 1
 -1
EOF
""".encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Parser against supplied instance facts & arbitrary filename
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename,exp_cust,exp_cap,exp_demand,exp_lb,exp_depot_xy",
    [
        ("Instance_1.vrp", 400, 745, 21275, 29, (0.0, 0.0)),
        ("Instance_2.vrp", 410, 216, 3901, 19, (175.0, 821.0)),
        ("Instance_3.vrp", 428, 536, 32261, 61, (238.0, 446.0)),
    ],
)
def test_parser_instance_facts(filename, exp_cust, exp_cap, exp_demand, exp_lb, exp_depot_xy):
    p = ROOT / filename
    if not p.exists():
        pytest.skip(f"{filename} not present locally")
    inst = parse_vrp_bytes(p.read_bytes(), filename)
    assert inst.num_customers == exp_cust
    assert inst.capacity == exp_cap
    assert int(inst.total_demand) == exp_demand
    assert inst.min_vehicles_lb == exp_lb
    assert (float(inst.coords[inst.depot_index, 0]), float(inst.coords[inst.depot_index, 1])) == exp_depot_xy


def test_accepts_arbitrary_filename():
    inst = parse_vrp_bytes(VALID_MINI_VRP, "custom_client_upload_2026_v9.vrp")
    assert inst.num_customers == 5
    assert inst.capacity == 20.0
    assert inst.min_vehicles_lb == 2


# ---------------------------------------------------------------------------
# 2. Every invalid-file case generated in memory
# ---------------------------------------------------------------------------
def test_invalid_files_in_memory():
    # Empty file
    with pytest.raises(VRPParseError, match="empty"):
        parse_vrp_bytes(b"   \r\n  ", "empty.vrp")

    # Binary / non-text file
    with pytest.raises(VRPParseError, match="binary|non-text"):
        parse_vrp_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image.vrp")

    # Wrong file extension
    with pytest.raises(VRPParseError, match="Unsupported file type"):
        parse_vrp_bytes(VALID_MINI_VRP, "wrong.txt")

    # Missing CAPACITY
    no_cap = VALID_MINI_VRP.replace(b"CAPACITY : 20\n", b"")
    with pytest.raises(VRPParseError, match="CAPACITY"):
        parse_vrp_bytes(no_cap, "nocap.vrp")

    # Missing DIMENSION
    no_dim = VALID_MINI_VRP.replace(b"DIMENSION : 6\n", b"")
    with pytest.raises(VRPParseError, match="DIMENSION"):
        parse_vrp_bytes(no_dim, "nodim.vrp")

    # Missing NODE_COORD_SECTION
    no_coords = b"NAME: X\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n"
    with pytest.raises(VRPParseError, match="NODE_COORD_SECTION"):
        parse_vrp_bytes(no_coords, "nocoords.vrp")

    # Missing DEMAND_SECTION
    no_dem = b"NAME: X\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\nNODE_COORD_SECTION\n1 0 0\n2 1 1\nDEPOT_SECTION\n1\n-1\nEOF\n"
    with pytest.raises(VRPParseError, match="DEMAND_SECTION"):
        parse_vrp_bytes(no_dem, "nodem.vrp")

    # Missing DEPOT_SECTION
    no_dep = b"NAME: X\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\nNODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 0\n2 5\nEOF\n"
    with pytest.raises(VRPParseError, match="DEPOT_SECTION"):
        parse_vrp_bytes(no_dep, "nodep.vrp")

    # Node count mismatch vs DIMENSION
    mismatch = VALID_MINI_VRP.replace(b"DIMENSION : 6", b"DIMENSION : 7")
    with pytest.raises(VRPParseError, match="mismatch"):
        parse_vrp_bytes(mismatch, "mismatch.vrp")

    # Duplicate node IDs
    dup = VALID_MINI_VRP.replace(b"6\t-10\t10", b"5\t-10\t10")
    with pytest.raises(VRPParseError, match="Duplicate"):
        parse_vrp_bytes(dup, "dup.vrp")

    # Non-numeric node ID
    non_num = VALID_MINI_VRP.replace(b"6\t-10\t10", b"SIX\t-10\t10")
    with pytest.raises(VRPParseError, match="Non-numeric"):
        parse_vrp_bytes(non_num, "nonnum.vrp")

    # Negative demand
    neg_dem = VALID_MINI_VRP.replace(b"6 5", b"6 -3")
    with pytest.raises(VRPParseError, match="Negative demand"):
        parse_vrp_bytes(neg_dem, "neg.vrp")

    # Customer demand exceeding capacity -> proven infeasible
    over_cap = VALID_MINI_VRP.replace(b"6 5", b"6 25")
    with pytest.raises(VRPParseError, match="Proven infeasible"):
        parse_vrp_bytes(over_cap, "overcap.vrp")

    # Unsupported EDGE_WEIGHT_TYPE
    bad_ewt = VALID_MINI_VRP.replace(b"EUC_2D", b"GEO")
    with pytest.raises(VRPParseError, match="Unsupported EDGE_WEIGHT_TYPE"):
        parse_vrp_bytes(bad_ewt, "geo.vrp")


# ---------------------------------------------------------------------------
# 3. Independent checker detects deliberately corrupted solutions
# ---------------------------------------------------------------------------
def test_checker_detects_corruptions():
    inst = parse_vrp_bytes(VALID_MINI_VRP, "mini.vrp")
    res = solve_cvrp(inst, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    ok = validate_solution(inst, res.routes, reported_distance=res.total_distance)
    assert ok.is_feasible

    # Wrong reported distance
    bad_dist = validate_solution(inst, res.routes, reported_distance=res.total_distance + 1)
    assert not bad_dist.is_feasible

    # Missing customer
    missing = [list(r) for r in res.routes]
    missing[0] = [missing[0][0]] + missing[0][2:]
    assert not validate_solution(inst, missing).is_feasible

    # Duplicate customer
    dup_routes = [list(r) for r in res.routes]
    dup_routes[0].insert(1, dup_routes[0][1])
    assert not validate_solution(inst, dup_routes).is_feasible

    # Capacity overflow (all customers on one route: total demand 35 > 20)
    overload = [[1, 2, 3, 4, 5, 6, 1]]
    assert not validate_solution(inst, overload).is_feasible

    # Empty route
    with_empty = [list(r) for r in res.routes] + [[]]
    assert not validate_solution(inst, with_empty).is_feasible

    # Wrong depot start/end
    bad_depot = [[2, 3, 4, 1], [1, 5, 6, 1]]
    assert not validate_solution(inst, bad_depot).is_feasible


# ---------------------------------------------------------------------------
# 4. All three supplied instances solved feasibly within 30s
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("filename", ["Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp"])
def test_supplied_instances_feasible_within_30s(filename):
    p = ROOT / filename
    if not p.exists():
        pytest.skip(f"{filename} not present locally")
    inst = parse_vrp_bytes(p.read_bytes(), filename)
    res = solve_cvrp(inst, time_limit=2.0, seed=42, engine=DEFAULT_ENGINE)
    assert res.total_time <= 30.0
    val = validate_solution(inst, res.routes, reported_distance=res.total_distance)
    assert val.is_feasible, f"Violations on {filename}: {val.violations}"
    assert res.total_distance == val.recomputed_total_distance
    assert res.total_distance <= res.constructive_distance


# ---------------------------------------------------------------------------
# 5. Baseline reproduction by no-change scenario & modified instance sensitivity
# ---------------------------------------------------------------------------
def test_no_change_scenario_reproduces_baseline_and_modified_differs():
    inst = parse_vrp_bytes(VALID_MINI_VRP, "mini.vrp")
    base = solve_cvrp(inst, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    same_inst = build_scenario_instance(inst, capacity=inst.capacity, demand_scale_pct=0.0)
    same_res = solve_cvrp(same_inst, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    assert same_res.total_distance == base.total_distance
    assert same_res.routes == base.routes

    # Modified instance (different depot coordinates & tighter capacity)
    mod_inst = build_scenario_instance(inst, capacity=15.0, depot_coords=(50.0, 50.0))
    mod_res = solve_cvrp(mod_inst, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    mod_val = validate_solution(mod_inst, mod_res.routes, reported_distance=mod_res.total_distance)
    assert mod_val.is_feasible
    assert mod_res.total_distance != base.total_distance


# ---------------------------------------------------------------------------
# 6. Advanced analyses & edge cases
# ---------------------------------------------------------------------------
def test_advanced_analyses_and_edge_cases():
    inst = parse_vrp_bytes(VALID_MINI_VRP, "mini.vrp")
    res = solve_cvrp(inst, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    val = validate_solution(inst, res.routes, reported_distance=res.total_distance)
    assump = CostAssumptions(fixed_cost_per_vehicle=100.0, cost_per_distance=2.0, co2_per_distance=0.5)

    # Cost-to-serve + empty routes edge case
    cts = compute_cost_to_serve(inst, res.routes, assumptions=assump)
    assert len(cts) == inst.num_customers
    assert (cts["removal_saving_dist"] >= 0).all()
    cts_empty = compute_cost_to_serve(inst, [], assumptions=assump)
    assert cts_empty.empty

    # Fleet trade-off including proven infeasible fleet limit (1 < LB=2)
    ft = run_fleet_tradeoff(
        inst, min_fleet=1, max_fleet=3, per_point_time_limit=1.0, seed=42, engine=DEFAULT_ENGINE, assumptions=assump
    )
    ft_df = ft["table"]
    assert len(ft_df) == 3
    row_k1 = ft_df[ft_df["fleet_limit"] == 1].iloc[0]
    assert bool(row_k1["proven_infeasible"]) is True
    assert bool(row_k1["feasible"]) is False
    assert ft_df[ft_df["fleet_limit"] == 3].iloc[0]["feasible"]

    # Demand risk: normal variation + zero demand variation edge case
    dr = run_demand_risk_mc(inst, res.routes, cv_pct=20.0, n_runs=500, seed=42)
    assert 0.0 <= dr["plan_overflow_prob_pct"] <= 100.0
    assert len(dr["route_risk_table"]) == len(res.routes)
    dr_zero = run_demand_risk_mc(inst, res.routes, cv_pct=0.0, n_runs=500, seed=42)
    assert dr_zero["plan_overflow_prob_pct"] == 0.0
    assert dr_zero["expected_total_excess"] == 0.0

    # Plan comparison: valid .sol, CVRPLIB offset, malformed .sol, and un-repaired invalid plan
    sol_lines = [
        f"Route #{i}: {' '.join(str(n) for n in r[1:-1])}"
        for i, r in enumerate(res.routes, start=1)
    ]
    sol_bytes = ("\n".join(sol_lines) + f"\nCost {res.total_distance}\n").encode("utf-8")
    pc = parse_external_plan(sol_bytes, "plan.sol", inst, id_convention="original")
    assert pc["validation"].is_feasible
    assert pc["validation"].recomputed_total_distance == res.total_distance

    # Malformed .sol
    with pytest.raises(PlanParseError):
        parse_external_plan(b"Not a valid sol file\nhello world\n", "bad.sol", inst)

    # Un-repaired infeasible .sol (missing customers)
    bad_sol = b"Route #1: 2 3\n"
    pc_bad = parse_external_plan(bad_sol, "incomplete.sol", inst, id_convention="original")
    assert not pc_bad["validation"].is_feasible

    # Depot what-if
    sugg = compute_depot_suggestions(inst)
    assert "demand_weighted_centroid" in sugg and "weiszfeld_geometric_median" in sugg
    dw = run_depot_whatif(inst, sugg["weiszfeld_geometric_median"], time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    assert dw["validation"].is_feasible

    # Management insights
    insights = generate_management_insights(
        instance=inst,
        baseline_res=res,
        baseline_val=val,
        assumptions=assump,
        cost_to_serve_df=cts,
        fleet_tradeoff=ft,
        demand_risk=dr,
        plan_comparison=pc,
        depot_whatif=dw,
    )
    assert len(insights) >= 6
    assert all(i["tag"] in ("Current plan", "Estimate", "Hypothetical scenario") for i in insights)


# ---------------------------------------------------------------------------
# 7. Session isolation
# ---------------------------------------------------------------------------
def test_session_isolation():
    inst_a = parse_vrp_bytes(VALID_MINI_VRP, "session_a.vrp")
    vrp_b = VALID_MINI_VRP.replace(b"CAPACITY : 20", b"CAPACITY : 15").replace(b"MiniTest", b"SessionB")
    inst_b = parse_vrp_bytes(vrp_b, "session_b.vrp")

    res_a = solve_cvrp(inst_a, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)
    res_b = solve_cvrp(inst_b, time_limit=1.0, seed=42, engine=DEFAULT_ENGINE)

    # Modifying inst_b or solving it must not mutate inst_a or res_a
    assert inst_a.name == "MiniTest" and inst_b.name == "SessionB"
    assert inst_a.capacity == 20.0 and inst_b.capacity == 15.0
    assert validate_solution(inst_a, res_a.routes, reported_distance=res_a.total_distance).is_feasible
    assert validate_solution(inst_b, res_b.routes, reported_distance=res_b.total_distance).is_feasible
