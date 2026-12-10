"""Independent feasibility and distance validator for CVRP solutions.

Does not share any state, data structures, or distance matrices with the solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from vrp_parser import CVRPInstance


@dataclass
class ValidationResult:
    is_feasible: bool
    violations: list[str] = field(default_factory=list)
    recomputed_total_distance: int = 0
    recomputed_unrounded_distance: float = 0.0
    route_stats: list[dict] = field(default_factory=list)


def _euc_2d_int(x1: float, y1: float, x2: float, y2: float) -> tuple[int, float]:
    d = math.hypot(x1 - x2, y1 - y2)
    return int(math.floor(d + 0.5)), d


def validate_solution(
    instance: CVRPInstance,
    routes: list[list[int]],
    reported_distance: int | float | None = None,
    max_vehicles: int | None = None,
    max_route_distance: float | None = None,
) -> ValidationResult:
    """Independently verify routes against the CVRP instance and constraints.

    Parameters
    ----------
    instance:
        Parsed CVRPInstance.
    routes:
        List of routes, each a list of node IDs starting and ending at instance.depot_id.
    reported_distance:
        Total integer distance reported by the solver to cross-check.
    max_vehicles:
        Optional maximum allowed number of nonempty routes.
    max_route_distance:
        Optional maximum allowed integer distance per route.
    """
    violations: list[str] = []
    depot_id = instance.depot_id
    id_to_idx = instance.id_to_index

    visited_counts: dict[int, int] = {
        instance.node_ids[i]: 0 for i in instance.customer_indices
    }

    total_int_dist = 0
    total_float_dist = 0.0
    route_stats: list[dict] = []

    nonempty_routes: list[list[int]] = []
    for raw_idx, r in enumerate(routes, start=1):
        if len(r) == 0:
            violations.append(f"Route {raw_idx} is empty.")
        else:
            nonempty_routes.append(r)

    if max_vehicles is not None and len(nonempty_routes) > max_vehicles:
        violations.append(
            f"Fleet size limit exceeded: {len(nonempty_routes)} vehicles used > max {max_vehicles}."
        )

    for r_idx, route in enumerate(nonempty_routes, start=1):
        if len(route) < 3:
            violations.append(f"Route {r_idx} has fewer than 3 nodes ({route}); cannot serve a customer.")
            continue

        if route[0] != depot_id or route[-1] != depot_id:
            violations.append(
                f"Route {r_idx} must start and end at depot {depot_id}, got {route[0]} -> ... -> {route[-1]}."
            )

        unknown = [nid for nid in route if nid not in id_to_idx]
        if unknown:
            violations.append(f"Route {r_idx} contains unknown node ID(s): {unknown[:5]}.")
            continue

        # Check intermediate depot visits
        if depot_id in route[1:-1]:
            violations.append(f"Route {r_idx} visits depot {depot_id} mid-route.")

        customers_in_route = route[1:-1]
        for nid in customers_in_route:
            if nid in visited_counts:
                visited_counts[nid] += 1

        route_load = sum(float(instance.demands[id_to_idx[nid]]) for nid in customers_in_route)
        if route_load > instance.capacity + 1e-9:
            violations.append(
                f"Route {r_idx} exceeds vehicle capacity: load {route_load:g} > {instance.capacity:g}."
            )

        r_int_dist = 0
        r_float_dist = 0.0
        for a, b in zip(route[:-1], route[1:]):
            ia, ib = id_to_idx[a], id_to_idx[b]
            x1, y1 = float(instance.coords[ia, 0]), float(instance.coords[ia, 1])
            x2, y2 = float(instance.coords[ib, 0]), float(instance.coords[ib, 1])
            di, df = _euc_2d_int(x1, y1, x2, y2)
            r_int_dist += di
            r_float_dist += df

        if max_route_distance is not None and r_int_dist > max_route_distance:
            violations.append(
                f"Route {r_idx} exceeds max route distance: {r_int_dist} > {max_route_distance:g}."
            )

        total_int_dist += r_int_dist
        total_float_dist += r_float_dist

        util_pct = (route_load / instance.capacity * 100.0) if instance.capacity > 0 else 0.0
        route_stats.append(
            {
                "vehicle": r_idx,
                "stops": len(customers_in_route),
                "distance": r_int_dist,
                "unrounded_distance": round(r_float_dist, 2),
                "load": round(route_load, 4),
                "capacity": instance.capacity,
                "utilization_pct": round(util_pct, 2),
                "sequence": " -> ".join(str(n) for n in route),
                "node_ids": list(route),
            }
        )

    missing = [nid for nid, cnt in visited_counts.items() if cnt == 0]
    if missing:
        violations.append(
            f"{len(missing)} customer(s) not visited (e.g. {missing[:5]})."
        )

    duplicates = [nid for nid, cnt in visited_counts.items() if cnt > 1]
    if duplicates:
        violations.append(
            f"{len(duplicates)} customer(s) visited more than once (e.g. {duplicates[:5]})."
        )

    if reported_distance is not None and int(reported_distance) != total_int_dist:
        violations.append(
            f"Reported total distance ({reported_distance}) does not match recomputed distance ({total_int_dist})."
        )

    # Add share of total distance
    for stat in route_stats:
        stat["distance_share_pct"] = (
            round(stat["distance"] / total_int_dist * 100.0, 2) if total_int_dist > 0 else 0.0
        )

    return ValidationResult(
        is_feasible=len(violations) == 0,
        violations=violations,
        recomputed_total_distance=total_int_dist,
        recomputed_unrounded_distance=round(total_float_dist, 2),
        route_stats=route_stats,
    )
