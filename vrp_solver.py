"""Custom Python/NumPy CVRP solver: Clarke-Wright Savings + Iterated Local Search (VND).

Implements all routing heuristics from scratch using Python and NumPy.
No external routing solvers or precomputed routes are used.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
import numpy as np

from vrp_parser import CVRPInstance, compute_distance_matrices


ENGINE_LABELS: dict[str, str] = {
    "sisr_sa": "Custom SISR-SA (String-Removal Ruin-and-Recreate + SA + VND)",
    "ils_vnd": "Custom ILS-VND (Iterated Local Search + VND)",
    "clarke_wright": "Clarke-Wright Savings (Constructive Baseline)",
}

DEFAULT_ENGINE = "sisr_sa"


@dataclass
class SolveResult:
    routes: list[list[int]]  # list of routes as node IDs [depot, ..., depot]
    total_distance: int
    constructive_distance: int
    construction_time: float
    improvement_time: float
    total_time: float
    best_found_time: float
    improvement_pct: float
    vehicles_used: int
    lower_bound_vehicles: int
    convergence_history: list[tuple[float, int]] = field(default_factory=list)
    feasible_under_constraints: bool = True
    proven_infeasible: bool = False
    status_message: str = "Feasible heuristic solution found."
    seed: int = 42
    effort: str = "Balanced"
    engine: str = DEFAULT_ENGINE
    dist_matrix_time: float = 0.0
    first_feasible_distance: int = 0


def _route_distance(route: list[int], dist: np.ndarray) -> int:
    if len(route) < 2:
        return 0
    total = 0
    for i in range(len(route) - 1):
        total += int(dist[route[i], route[i + 1]])
    return total


def _clarke_wright_savings(
    instance: CVRPInstance,
    dist: np.ndarray,
    max_route_distance: float | None = None,
) -> list[list[int]]:
    """Parallel Clarke-Wright Savings constructive heuristic."""
    depot = instance.depot_index
    custs = instance.customer_indices
    n_cust = len(custs)
    cap = instance.capacity
    demands = instance.demands

    if n_cust == 0:
        return []

    # Initially each customer is in its own route: [depot, c, depot]
    # Track route_of[c], and for each route_id: list of customers, load, dist
    routes: dict[int, list[int]] = {}
    route_load: dict[int, float] = {}
    route_dist: dict[int, int] = {}
    route_of: dict[int, int] = {}

    for rid, c in enumerate(custs):
        routes[rid] = [c]
        route_load[rid] = float(demands[c])
        route_dist[rid] = int(dist[depot, c] + dist[c, depot])
        route_of[c] = rid

    if n_cust == 1:
        return [[depot, custs[0], depot]]

    # Vectorized savings computation for all customer pairs i < j
    c_arr = np.array(custs, dtype=np.int64)
    d_depot = dist[depot, c_arr]
    sub_dist = dist[np.ix_(c_arr, c_arr)]
    iu, ju = np.triu_indices(n_cust, k=1)
    savings = d_depot[iu] + d_depot[ju] - sub_dist[iu, ju]

    # Sort descending by savings
    order = np.argsort(-savings, kind="mergesort")
    iu_sorted = iu[order]
    ju_sorted = ju[order]
    sav_sorted = savings[order]

    for k in range(len(sav_sorted)):
        if sav_sorted[k] <= 0:
            break
        ci = int(c_arr[iu_sorted[k]])
        cj = int(c_arr[ju_sorted[k]])
        ri = route_of[ci]
        rj = route_of[cj]
        if ri == rj:
            continue

        if route_load[ri] + route_load[rj] > cap + 1e-9:
            continue

        seq_i = routes[ri]
        seq_j = routes[rj]

        # Check if ci and cj are at endpoints of their respective routes
        ci_start = seq_i[0] == ci
        ci_end = seq_i[-1] == ci
        cj_start = seq_j[0] == cj
        cj_end = seq_j[-1] == cj

        if not ((ci_start or ci_end) and (cj_start or cj_end)):
            continue

        new_dist = route_dist[ri] + route_dist[rj] - int(dist[depot, ci]) - int(dist[depot, cj]) + int(dist[ci, cj])
        if max_route_distance is not None and new_dist > max_route_distance:
            continue

        # Orient so ci is at end of seq_i and cj is at start of seq_j
        if ci_start and not ci_end:
            seq_i.reverse()
        if cj_end and not cj_start:
            seq_j.reverse()

        merged = seq_i + seq_j
        routes[ri] = merged
        route_load[ri] += route_load[rj]
        route_dist[ri] = new_dist
        for node in seq_j:
            route_of[node] = ri
        del routes[rj]
        del route_load[rj]
        del route_dist[rj]

    return [[depot] + seq + [depot] for seq in routes.values()]


def _intra_2opt_route(route: list[int], dist: np.ndarray) -> tuple[list[int], bool]:
    """First-improvement 2-opt on a single route [depot, ..., depot]."""
    n = len(route)
    if n <= 4:
        return route, False
    improved_any = False
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            a, b = route[i - 1], route[i]
            dab = int(dist[a, b])
            for j in range(i + 1, n - 1):
                c, d = route[j], route[j + 1]
                delta = int(dist[a, c]) + int(dist[b, d]) - dab - int(dist[c, d])
                if delta < 0:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    improved = True
                    improved_any = True
                    break
            if improved:
                break
    return route, improved_any


def _intra_or_opt_route(route: list[int], dist: np.ndarray) -> tuple[list[int], bool]:
    """Intra-route 1-node and 2-node relocate."""
    n = len(route)
    if n <= 4:
        return route, False
    improved_any = False
    for seg_len in (1, 2):
        if n - 2 <= seg_len:
            continue
        improved = True
        while improved:
            improved = False
            for i in range(1, n - seg_len):
                prev_i = route[i - 1]
                first_s = route[i]
                last_s = route[i + seg_len - 1]
                next_i = route[i + seg_len]
                remove_delta = int(dist[prev_i, next_i]) - int(dist[prev_i, first_s]) - int(dist[last_s, next_i])
                for j in range(1, n):
                    if i <= j <= i + seg_len:
                        continue
                    p = route[j - 1]
                    q = route[j]
                    insert_delta = int(dist[p, first_s]) + int(dist[last_s, q]) - int(dist[p, q])
                    if remove_delta + insert_delta < 0:
                        seg = route[i : i + seg_len]
                        if j < i:
                            new_route = route[:j] + seg + route[j:i] + route[i + seg_len :]
                        else:
                            new_route = route[:i] + route[i + seg_len : j] + seg + route[j:]
                        route[:] = new_route
                        improved = True
                        improved_any = True
                        break
                if improved:
                    break
    return route, improved_any


def _vnd_improve(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    neighbors: dict[int, list[int]],
    deadline: float,
    max_route_distance: float | None = None,
    use_two_opt_star: bool = True,
) -> list[list[int]]:
    """Variable Neighborhood Descent with candidate lists and strict deadline."""
    routes = [list(r) for r in routes if len(r) > 2]
    r_loads = [sum(float(demands[c]) for c in r[1:-1]) for r in routes]
    r_dists = [_route_distance(r, dist) for r in routes]

    # Initial intra-route polish
    for idx in range(len(routes)):
        if time.monotonic() >= deadline:
            return routes
        routes[idx], _ = _intra_2opt_route(routes[idx], dist)
        routes[idx], _ = _intra_or_opt_route(routes[idx], dist)
        r_dists[idx] = _route_distance(routes[idx], dist)

    # Map customer -> (route_idx, pos_in_route)
    def build_pos_map() -> dict[int, tuple[int, int]]:
        pmap: dict[int, tuple[int, int]] = {}
        for r_idx, r in enumerate(routes):
            for p in range(1, len(r) - 1):
                pmap[r[p]] = (r_idx, p)
        return pmap

    improved = True
    while improved and time.monotonic() < deadline:
        improved = False
        pos_map = build_pos_map()

        # 1. Inter-route Relocate (1-0) using candidate lists
        customers = list(pos_map.keys())
        for u in customers:
            if time.monotonic() >= deadline:
                break
            if u not in pos_map:
                continue
            ri, pi = pos_map[u]
            route_i = routes[ri]
            du = float(demands[u])
            u_prev, u_next = route_i[pi - 1], route_i[pi + 1]
            rem_delta = int(dist[u_prev, u_next]) - int(dist[u_prev, u]) - int(dist[u, u_next])

            best_delta = 0
            best_move = None  # (rj, insert_pos)

            for v in neighbors[u]:
                if v not in pos_map:
                    continue
                rj, pj = pos_map[v]
                if ri == rj:
                    continue
                if r_loads[rj] + du > capacity + 1e-9:
                    continue
                route_j = routes[rj]
                # Try inserting u before v (at pj) or after v (at pj + 1)
                for ins_pos in (pj, pj + 1):
                    a, b = route_j[ins_pos - 1], route_j[ins_pos]
                    ins_delta = int(dist[a, u]) + int(dist[u, b]) - int(dist[a, b])
                    delta = rem_delta + ins_delta
                    if delta < best_delta:
                        if max_route_distance is not None and r_dists[rj] + ins_delta > max_route_distance:
                            continue
                        best_delta = delta
                        best_move = (rj, ins_pos, ins_delta)

            if best_move is not None:
                rj, ins_pos, ins_delta = best_move
                # Apply relocate
                route_i.pop(pi)
                routes[rj].insert(ins_pos, u)
                r_loads[ri] -= du
                r_loads[rj] += du
                r_dists[ri] += rem_delta
                r_dists[rj] += ins_delta
                # Polish affected routes
                routes[ri], _ = _intra_2opt_route(routes[ri], dist)
                routes[rj], _ = _intra_2opt_route(routes[rj], dist)
                r_dists[ri] = _route_distance(routes[ri], dist)
                r_dists[rj] = _route_distance(routes[rj], dist)
                improved = True
                # Rebuild pos_map for affected routes
                for p in range(1, len(routes[ri]) - 1):
                    pos_map[routes[ri][p]] = (ri, p)
                for p in range(1, len(routes[rj]) - 1):
                    pos_map[routes[rj][p]] = (rj, p)

        if time.monotonic() >= deadline:
            break

        # Remove empty routes if any
        if any(len(r) <= 2 for r in routes):
            kept = [(r, l, d) for r, l, d in zip(routes, r_loads, r_dists) if len(r) > 2]
            routes = [x[0] for x in kept]
            r_loads = [x[1] for x in kept]
            r_dists = [x[2] for x in kept]
            pos_map = build_pos_map()

        # 2. Inter-route Swap (1-1) using candidate lists
        customers = list(pos_map.keys())
        for u in customers:
            if time.monotonic() >= deadline:
                break
            ri, pi = pos_map[u]
            route_i = routes[ri]
            du = float(demands[u])
            u_prev, u_next = route_i[pi - 1], route_i[pi + 1]
            u_old = int(dist[u_prev, u]) + int(dist[u, u_next])

            best_delta = 0
            best_swap = None

            for v in neighbors[u]:
                rj, pj = pos_map[v]
                if ri == rj:
                    continue
                dv = float(demands[v])
                if r_loads[ri] - du + dv > capacity + 1e-9:
                    continue
                if r_loads[rj] - dv + du > capacity + 1e-9:
                    continue
                route_j = routes[rj]
                v_prev, v_next = route_j[pj - 1], route_j[pj + 1]
                v_old = int(dist[v_prev, v]) + int(dist[v, v_next])
                u_new = int(dist[u_prev, v]) + int(dist[v, u_next])
                v_new = int(dist[v_prev, u]) + int(dist[u, v_next])
                delta_i = u_new - u_old
                delta_j = v_new - v_old
                delta = delta_i + delta_j
                if delta < best_delta:
                    if max_route_distance is not None:
                        if r_dists[ri] + delta_i > max_route_distance or r_dists[rj] + delta_j > max_route_distance:
                            continue
                    best_delta = delta
                    best_swap = (rj, pj, v, dv, delta_i, delta_j)

            if best_swap is not None:
                rj, pj, v, dv, delta_i, delta_j = best_swap
                route_i[pi] = v
                routes[rj][pj] = u
                r_loads[ri] = r_loads[ri] - du + dv
                r_loads[rj] = r_loads[rj] - dv + du
                routes[ri], _ = _intra_2opt_route(routes[ri], dist)
                routes[rj], _ = _intra_2opt_route(routes[rj], dist)
                r_dists[ri] = _route_distance(routes[ri], dist)
                r_dists[rj] = _route_distance(routes[rj], dist)
                improved = True
                for p in range(1, len(routes[ri]) - 1):
                    pos_map[routes[ri][p]] = (ri, p)
                for p in range(1, len(routes[rj]) - 1):
                    pos_map[routes[rj][p]] = (rj, p)

        if time.monotonic() >= deadline:
            break

        # 3. Inter-route 2-opt* (tail swap) using candidate lists
        if use_two_opt_star:
            pos_map = build_pos_map()
            # Precompute prefix loads and prefix distances per route
            pref_loads = []
            pref_dists = []
            for r in routes:
                pl = [0.0] * len(r)
                pd = [0] * len(r)
                for k in range(1, len(r)):
                    pl[k] = pl[k - 1] + (float(demands[r[k]]) if k < len(r) - 1 else 0.0)
                    pd[k] = pd[k - 1] + int(dist[r[k - 1], r[k]])
                pref_loads.append(pl)
                pref_dists.append(pd)

            customers = list(pos_map.keys())
            for u in customers:
                if time.monotonic() >= deadline:
                    break
                if u not in pos_map:
                    continue
                ri, pi = pos_map[u]
                route_i = routes[ri]
                if pi >= len(route_i) - 1:
                    continue
                u_next = route_i[pi + 1]
                head_i_load = pref_loads[ri][pi]
                tail_i_load = r_loads[ri] - head_i_load

                for v in neighbors[u]:
                    if v not in pos_map:
                        continue
                    rj, pj = pos_map[v]
                    if ri == rj:
                        continue
                    route_j = routes[rj]
                    if pj >= len(route_j) - 1:
                        continue
                    v_next = route_j[pj + 1]
                    head_j_load = pref_loads[rj][pj]
                    tail_j_load = r_loads[rj] - head_j_load

                    new_load_i = head_i_load + tail_j_load
                    new_load_j = head_j_load + tail_i_load
                    if new_load_i > capacity + 1e-9 or new_load_j > capacity + 1e-9:
                        continue

                    delta = (
                        int(dist[u, v_next]) + int(dist[v, u_next])
                        - int(dist[u, u_next]) - int(dist[v, v_next])
                    )
                    if delta < 0:
                        new_ri = route_i[: pi + 1] + route_j[pj + 1 :]
                        new_rj = route_j[: pj + 1] + route_i[pi + 1 :]
                        new_di = _route_distance(new_ri, dist)
                        new_dj = _route_distance(new_rj, dist)
                        if max_route_distance is not None:
                            if (len(new_ri) > 2 and new_di > max_route_distance) or (
                                len(new_rj) > 2 and new_dj > max_route_distance
                            ):
                                continue
                        routes[ri] = new_ri
                        routes[rj] = new_rj
                        r_loads[ri] = new_load_i
                        r_loads[rj] = new_load_j
                        r_dists[ri] = new_di
                        r_dists[rj] = new_dj
                        improved = True
                        break

                if improved:
                    break

            routes = [r for r in routes if len(r) > 2]
            r_loads = [sum(float(demands[c]) for c in r[1:-1]) for r in routes]
            r_dists = [_route_distance(r, dist) for r in routes]

    return [r for r in routes if len(r) > 2]


def _ruin_and_recreate(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    depot: int,
    rng: np.random.Generator,
    neighbors: dict[int, list[int]],
    ruin_count: int,
    max_vehicles: int | None = None,
    max_route_distance: float | None = None,
) -> list[list[int]]:
    """Remove a subset of spatially related + random customers and reinsert cheaply."""
    all_custs = [c for r in routes for c in r[1:-1]]
    if len(all_custs) <= 2:
        return [list(r) for r in routes]

    ruin_count = min(ruin_count, len(all_custs) - 1)
    seed_cust = int(rng.choice(all_custs))
    removed_set: set[int] = {seed_cust}

    # Add spatial neighbors of seed_cust
    for nb in neighbors[seed_cust]:
        if len(removed_set) >= max(2, ruin_count // 2):
            break
        if rng.random() < 0.75:
            removed_set.add(nb)

    # Fill remaining with random customers
    remaining_pool = [c for c in all_custs if c not in removed_set]
    if len(removed_set) < ruin_count and remaining_pool:
        extra = rng.choice(
            remaining_pool,
            size=min(ruin_count - len(removed_set), len(remaining_pool)),
            replace=False,
        )
        for c in extra:
            removed_set.add(int(c))

    new_routes = []
    r_loads = []
    r_dists = []
    for r in routes:
        cleaned = [depot] + [c for c in r[1:-1] if c not in removed_set] + [depot]
        if len(cleaned) > 2:
            new_routes.append(cleaned)
            r_loads.append(sum(float(demands[c]) for c in cleaned[1:-1]))
            r_dists.append(_route_distance(cleaned, dist))

    removed_list = list(removed_set)
    rng.shuffle(removed_list)

    for u in removed_list:
        du = float(demands[u])
        best_cost = math.inf
        best_pos = None  # (r_idx, ins_pos)

        for r_idx, r in enumerate(new_routes):
            if r_loads[r_idx] + du > capacity + 1e-9:
                continue
            for p in range(1, len(r)):
                a, b = r[p - 1], r[p]
                delta = int(dist[a, u]) + int(dist[u, b]) - int(dist[a, b])
                if delta < best_cost:
                    if max_route_distance is not None and r_dists[r_idx] + delta > max_route_distance:
                        continue
                    best_cost = delta
                    best_pos = (r_idx, p, delta)

        if best_pos is not None:
            r_idx, p, delta = best_pos
            new_routes[r_idx].insert(p, u)
            r_loads[r_idx] += du
            r_dists[r_idx] += delta
        else:
            # Open a new route if allowed
            new_r = [depot, u, depot]
            new_d = _route_distance(new_r, dist)
            if (max_vehicles is None or len(new_routes) < max_vehicles) and (
                max_route_distance is None or new_d <= max_route_distance
            ):
                new_routes.append(new_r)
                r_loads.append(du)
                r_dists.append(new_d)
            else:
                # Forced insertion into least-overloaded route (will be flagged if infeasible)
                if new_routes:
                    r_idx = int(np.argmin(r_loads))
                    new_routes[r_idx].insert(len(new_routes[r_idx]) - 1, u)
                    r_loads[r_idx] += du
                    r_dists[r_idx] = _route_distance(new_routes[r_idx], dist)
                else:
                    new_routes.append(new_r)
                    r_loads.append(du)
                    r_dists.append(new_d)

    return new_routes


def _try_reduce_fleet(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    depot: int,
    max_vehicles: int,
    max_route_distance: float | None = None,
) -> list[list[int]]:
    """Attempt to reduce route count to <= max_vehicles by emptying smallest routes."""
    cur = [list(r) for r in routes if len(r) > 2]
    while len(cur) > max_vehicles:
        # Pick the route with smallest load (tie-break: fewest stops)
        loads = [sum(float(demands[c]) for c in r[1:-1]) for r in cur]
        dists = [_route_distance(r, dist) for r in cur]
        target_idx = min(range(len(cur)), key=lambda i: (loads[i], len(cur[i])))
        target_custs = sorted(cur[target_idx][1:-1], key=lambda c: -float(demands[c]))

        rem_routes = [list(cur[i]) for i in range(len(cur)) if i != target_idx]
        rem_loads = [loads[i] for i in range(len(cur)) if i != target_idx]
        rem_dists = [dists[i] for i in range(len(cur)) if i != target_idx]

        all_placed = True
        for u in target_custs:
            du = float(demands[u])
            best_delta = math.inf
            best_pos = None
            for ri, r in enumerate(rem_routes):
                if rem_loads[ri] + du > capacity + 1e-9:
                    continue
                for p in range(1, len(r)):
                    a, b = r[p - 1], r[p]
                    delta = int(dist[a, u]) + int(dist[u, b]) - int(dist[a, b])
                    if delta < best_delta:
                        if max_route_distance is not None and rem_dists[ri] + delta > max_route_distance:
                            continue
                        best_delta = delta
                        best_pos = (ri, p, delta)
            if best_pos is None:
                all_placed = False
                break
            ri, p, delta = best_pos
            rem_routes[ri].insert(p, u)
            rem_loads[ri] += du
            rem_dists[ri] += delta

        if all_placed:
            cur = rem_routes
        else:
            break
    return cur


def _sisr_ruin_and_recreate(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    depot: int,
    rng: np.random.Generator,
    neighbors: dict[int, list[int]],
    avg_c: float = 10.0,
    max_l: float = 10.0,
    blink_rate: float = 0.015,
    max_vehicles: int | None = None,
    max_route_distance: float | None = None,
) -> list[list[int]]:
    """Slack Induction by String Removals (adjacent string / split-string ruin + blink greedy recreate)."""
    if not routes:
        return routes

    # Build customer -> route map
    cust_to_route: dict[int, int] = {}
    all_custs: list[int] = []
    for r_idx, r in enumerate(routes):
        for c in r[1:-1]:
            cust_to_route[c] = r_idx
            all_custs.append(c)

    if len(all_custs) <= 2:
        return [list(r) for r in routes]

    avg_route_len = len(all_custs) / max(1, len(routes))
    l_s_max = min(max_l, avg_route_len)
    k_s_max = max(1.0, (4.0 * avg_c) / (1.0 + l_s_max) - 1.0)
    k_s = int(math.floor(rng.uniform(0.0, k_s_max))) + 1

    seed_cust = all_custs[int(rng.integers(0, len(all_custs)))]
    adj_candidates = [seed_cust] + neighbors.get(seed_cust, [])

    removed_set: set[int] = set()
    ruined_routes: set[int] = set()

    for c_star in adj_candidates:
        if len(ruined_routes) >= k_s:
            break
        if c_star in removed_set or c_star not in cust_to_route:
            continue
        r_idx = cust_to_route[c_star]
        if r_idx in ruined_routes:
            continue
        ruined_routes.add(r_idx)

        tour = routes[r_idx][1:-1]
        t_len = len(tour)
        if t_len == 0:
            continue
        l_t_max = min(t_len, l_s_max)
        l_t = int(math.floor(rng.uniform(1.0, l_t_max + 1.0)))
        pos = tour.index(c_star)

        if rng.random() < 0.5 or l_t >= t_len:
            # Contiguous string removal containing c_star
            low = max(0, pos - l_t + 1)
            high = min(pos, t_len - l_t)
            start = int(rng.integers(low, high + 1)) if high > low else low
            for idx in range(start, start + l_t):
                removed_set.add(tour[idx])
        else:
            # Split string removal: remove l_t + m nodes except m preserved nodes in the middle
            m_max = t_len - l_t
            m = 1
            while m < m_max and rng.random() < 0.99:
                m += 1
            total_span = min(t_len, l_t + m)
            low = max(0, pos - total_span + 1)
            high = min(pos, t_len - total_span)
            start = int(rng.integers(low, high + 1)) if high > low else low
            span = tour[start : start + total_span]
            keep_start = int(rng.integers(0, max(1, len(span) - m + 1)))
            keep_set = set(span[keep_start : keep_start + m])
            for node in span:
                if node not in keep_set:
                    removed_set.add(node)

    # Rebuild partial routes
    new_routes: list[list[int]] = []
    r_loads: list[float] = []
    r_dists: list[int] = []
    for r in routes:
        cleaned = [depot] + [c for c in r[1:-1] if c not in removed_set] + [depot]
        if len(cleaned) > 2:
            new_routes.append(cleaned)
            r_loads.append(sum(float(demands[c]) for c in cleaned[1:-1]))
            r_dists.append(_route_distance(cleaned, dist))

    # Order removed customers using one of 4 SISR sort strategies
    removed_list = list(removed_set)
    strat = rng.random()
    if strat < 0.40:
        rng.shuffle(removed_list)
    elif strat < 0.80:
        removed_list.sort(key=lambda u: -float(demands[u]))
    elif strat < 0.90:
        removed_list.sort(key=lambda u: -int(dist[depot, u]))
    else:
        removed_list.sort(key=lambda u: int(dist[depot, u]))

    # Greedy insertion with blink rate
    for u in removed_list:
        du = float(demands[u])
        best_cost = math.inf
        best_pos = None

        for r_idx, r in enumerate(new_routes):
            if r_loads[r_idx] + du > capacity + 1e-9:
                continue
            r_dist_cur = r_dists[r_idx]
            for p in range(1, len(r)):
                a, b = r[p - 1], r[p]
                delta = int(dist[a, u]) + int(dist[u, b]) - int(dist[a, b])
                if delta < best_cost:
                    if max_route_distance is not None and r_dist_cur + delta > max_route_distance:
                        continue
                    if best_pos is not None and rng.random() < blink_rate:
                        continue
                    best_cost = delta
                    best_pos = (r_idx, p, delta)

        if best_pos is not None:
            r_idx, p, delta = best_pos
            new_routes[r_idx].insert(p, u)
            r_loads[r_idx] += du
            r_dists[r_idx] += delta
        else:
            new_r = [depot, u, depot]
            new_d = _route_distance(new_r, dist)
            if (max_vehicles is None or len(new_routes) < max_vehicles) and (
                max_route_distance is None or new_d <= max_route_distance
            ):
                new_routes.append(new_r)
                r_loads.append(du)
                r_dists.append(new_d)
            else:
                if new_routes:
                    r_idx = int(np.argmin(r_loads))
                    new_routes[r_idx].insert(len(new_routes[r_idx]) - 1, u)
                    r_loads[r_idx] += du
                    r_dists[r_idx] = _route_distance(new_routes[r_idx], dist)
                else:
                    new_routes.append(new_r)
                    r_loads.append(du)
                    r_dists.append(new_d)

    return new_routes


def solve_cvrp(
    instance: CVRPInstance,
    time_limit: float = 30.0,
    seed: int = 42,
    effort: str = "Balanced",
    max_vehicles: int | None = None,
    max_route_distance: float | None = None,
    restarts: int = 1,
    engine: str = DEFAULT_ENGINE,
) -> SolveResult:
    """Solve single-depot CVRP within a strict monotonic wall-clock time limit.

    Supported custom engines (no external routing solvers):
      - 'sisr_sa': Slack Induction by String Removals + Simulated Annealing + VND polish
      - 'ils_vnd': Iterated Local Search + Variable Neighborhood Descent
      - 'clarke_wright': Parallel Clarke-Wright Savings constructive baseline
    """
    if engine not in ENGINE_LABELS:
        engine = DEFAULT_ENGINE

    time_limit = max(0.5, min(30.0, float(time_limit)))
    start_time = time.monotonic()
    # Reserve 0.08s safety buffer so wall-clock total_time stays strictly <= time_limit
    deadline = start_time + max(0.2, time_limit - 0.08)

    depot = instance.depot_index
    custs = instance.customer_indices
    n_cust = len(custs)
    lb_vehicles = instance.min_vehicles_lb

    # Check proven infeasibility upfront
    if max_vehicles is not None and max_vehicles < lb_vehicles:
        elapsed = time.monotonic() - start_time
        return SolveResult(
            routes=[],
            total_distance=0,
            constructive_distance=0,
            construction_time=0.0,
            improvement_time=0.0,
            total_time=round(elapsed, 4),
            best_found_time=round(elapsed, 4),
            improvement_pct=0.0,
            vehicles_used=0,
            lower_bound_vehicles=lb_vehicles,
            convergence_history=[],
            feasible_under_constraints=False,
            proven_infeasible=True,
            status_message=(
                f"Proven infeasible: fleet limit ({max_vehicles}) is below the capacity "
                f"lower bound ({lb_vehicles} vehicles required)."
            ),
            seed=seed,
            effort=effort,
            engine=engine,
            dist_matrix_time=round(elapsed, 4),
            first_feasible_distance=0,
        )

    t_dm_start = time.monotonic()
    dist_int, _ = compute_distance_matrices(instance.coords)

    if max_route_distance is not None:
        too_far = [
            instance.node_ids[c]
            for c in custs
            if 2 * int(dist_int[depot, c]) > max_route_distance
        ]
        if too_far:
            elapsed = time.monotonic() - start_time
            return SolveResult(
                routes=[],
                total_distance=0,
                constructive_distance=0,
                construction_time=0.0,
                improvement_time=0.0,
                total_time=round(elapsed, 4),
                best_found_time=round(elapsed, 4),
                improvement_pct=0.0,
                vehicles_used=0,
                lower_bound_vehicles=lb_vehicles,
                convergence_history=[],
                feasible_under_constraints=False,
                proven_infeasible=True,
                status_message=(
                    f"Proven infeasible: round-trip distance from depot to customer(s) "
                    f"{too_far[:5]} exceeds max route distance ({max_route_distance:g})."
                ),
                seed=seed,
                effort=effort,
                engine=engine,
                dist_matrix_time=round(elapsed, 4),
                first_feasible_distance=0,
            )

    # Candidate list size by effort
    k_map = {"Fast": 20, "Balanced": 30, "Thorough": 42}
    cand_k = min(k_map.get(effort, 30), max(1, n_cust - 1))
    use_two_opt_star = effort != "Fast"

    c_arr = np.array(custs, dtype=np.int64)
    neighbors: dict[int, list[int]] = {}
    if n_cust > 1 and engine != "clarke_wright":
        sub = dist_int[np.ix_(c_arr, c_arr)]
        for idx, u in enumerate(custs):
            row = sub[idx]
            order = np.argsort(row, kind="mergesort")
            neighbors[u] = [int(c_arr[j]) for j in order[1 : cand_k + 1]]
    else:
        for u in custs:
            neighbors[u] = []
    dist_matrix_time = time.monotonic() - t_dm_start

    # Phase 1: Constructive heuristic (Clarke-Wright Savings — baseline & fallback)
    t_cw_start = time.monotonic()
    cw_routes = _clarke_wright_savings(instance, dist_int, max_route_distance=max_route_distance)
    if max_vehicles is not None and len(cw_routes) > max_vehicles:
        cw_routes = _try_reduce_fleet(
            cw_routes, dist_int, instance.demands, instance.capacity, depot,
            max_vehicles, max_route_distance=max_route_distance,
        )
    construction_time = time.monotonic() - t_cw_start
    constructive_dist = sum(_route_distance(r, dist_int) for r in cw_routes)
    best_found_time = time.monotonic() - start_time

    def _constraints_ok(rts: list[list[int]]) -> bool:
        if not rts:
            return n_cust == 0
        if max_vehicles is not None and len(rts) > max_vehicles:
            return False
        if max_route_distance is not None:
            for r in rts:
                if _route_distance(r, dist_int) > max_route_distance:
                    return False
        for r in rts:
            if sum(float(instance.demands[c]) for c in r[1:-1]) > instance.capacity + 1e-9:
                return False
        return True

    best_routes = [list(r) for r in cw_routes]
    best_dist = constructive_dist
    best_feasible = _constraints_ok(best_routes)
    first_feasible_distance = best_dist if best_feasible else 0
    convergence: list[tuple[float, int]] = [(round(best_found_time, 3), best_dist)]

    # Phase 2: Metaheuristic Optimization
    imp_start = time.monotonic()
    if engine != "clarke_wright" and time.monotonic() < deadline and n_cust >= 2:
        initial_vnd = _vnd_improve(
            cw_routes,
            dist_int,
            instance.demands,
            instance.capacity,
            neighbors,
            deadline,
            max_route_distance=max_route_distance,
            use_two_opt_star=use_two_opt_star,
        )
        if max_vehicles is not None and len(initial_vnd) > max_vehicles:
            initial_vnd = _try_reduce_fleet(
                initial_vnd, dist_int, instance.demands, instance.capacity, depot,
                max_vehicles, max_route_distance=max_route_distance,
            )
        cur_dist = sum(_route_distance(r, dist_int) for r in initial_vnd)
        cur_feas = _constraints_ok(initial_vnd)
        if cur_feas and first_feasible_distance == 0:
            first_feasible_distance = cur_dist
        if (cur_feas and not best_feasible) or (cur_feas == best_feasible and cur_dist < best_dist):
            best_routes = [list(r) for r in initial_vnd]
            best_dist = cur_dist
            best_feasible = cur_feas
            best_found_time = time.monotonic() - start_time
            convergence.append((round(best_found_time, 3), best_dist))

        if engine == "ils_vnd":
            n_restarts = max(1, int(restarts))
            ruin_base = max(6, min(24, n_cust // 18))
            remaining_budget = max(0.0, deadline - time.monotonic())
            slice_budget = remaining_budget / n_restarts

            for r_idx in range(n_restarts):
                if time.monotonic() >= deadline:
                    break
                restart_deadline = min(deadline, time.monotonic() + slice_budget) if n_restarts > 1 else deadline
                rng = np.random.default_rng(seed + r_idx * 1000)
                local_best_routes = [list(r) for r in initial_vnd]
                local_best_dist = cur_dist
                local_best_feas = cur_feas

                while time.monotonic() < restart_deadline:
                    ruin_k = int(rng.integers(max(4, ruin_base // 2), max(6, ruin_base + 4)))
                    cand_routes = _ruin_and_recreate(
                        local_best_routes,
                        dist_int,
                        instance.demands,
                        instance.capacity,
                        depot,
                        rng,
                        neighbors,
                        ruin_k,
                        max_vehicles=max_vehicles,
                        max_route_distance=max_route_distance,
                    )
                    if time.monotonic() >= restart_deadline:
                        break
                    cand_routes = _vnd_improve(
                        cand_routes,
                        dist_int,
                        instance.demands,
                        instance.capacity,
                        neighbors,
                        restart_deadline,
                        max_route_distance=max_route_distance,
                        use_two_opt_star=use_two_opt_star,
                    )
                    if max_vehicles is not None and len(cand_routes) > max_vehicles:
                        cand_routes = _try_reduce_fleet(
                            cand_routes, dist_int, instance.demands, instance.capacity, depot,
                            max_vehicles, max_route_distance=max_route_distance,
                        )
                    cand_dist = sum(_route_distance(r, dist_int) for r in cand_routes)
                    cand_feas = _constraints_ok(cand_routes)
                    if cand_feas and first_feasible_distance == 0:
                        first_feasible_distance = cand_dist
                    if (cand_feas and not local_best_feas) or (cand_feas == local_best_feas and cand_dist < local_best_dist):
                        local_best_routes = [list(r) for r in cand_routes]
                        local_best_dist = cand_dist
                        local_best_feas = cand_feas
                    if (cand_feas and not best_feasible) or (cand_feas == best_feasible and cand_dist < best_dist):
                        best_routes = [list(r) for r in cand_routes]
                        best_dist = cand_dist
                        best_feasible = cand_feas
                        best_found_time = time.monotonic() - start_time
                        convergence.append((round(best_found_time, 3), best_dist))

        elif engine == "sisr_sa":
            rng = np.random.default_rng(seed)
            cur_routes = [list(r) for r in initial_vnd]
            cur_d = cur_dist
            cur_f = cur_feas
            sa_start = time.monotonic()
            sa_total = max(0.05, deadline - sa_start)
            t_initial = max(1.0, 0.008 * max(1, best_dist))
            t_final = max(0.05, 0.0002 * max(1, best_dist))
            iters = 0
            stagnation = 0

            while time.monotonic() < deadline:
                iters += 1
                progress = min(1.0, (time.monotonic() - sa_start) / sa_total)
                temp = t_initial * ((t_final / t_initial) ** progress)

                cand_routes = _sisr_ruin_and_recreate(
                    cur_routes,
                    dist_int,
                    instance.demands,
                    instance.capacity,
                    depot,
                    rng,
                    neighbors,
                    avg_c=10.0,
                    max_l=10.0,
                    blink_rate=0.015,
                    max_vehicles=max_vehicles,
                    max_route_distance=max_route_distance,
                )
                if time.monotonic() >= deadline:
                    break

                # Fast intra-route 2-opt on every iteration
                for ri in range(len(cand_routes)):
                    cand_routes[ri], _ = _intra_2opt_route(cand_routes[ri], dist_int)

                if max_vehicles is not None and len(cand_routes) > max_vehicles:
                    cand_routes = _try_reduce_fleet(
                        cand_routes, dist_int, instance.demands, instance.capacity, depot,
                        max_vehicles, max_route_distance=max_route_distance,
                    )

                cand_dist = sum(_route_distance(r, dist_int) for r in cand_routes)
                cand_feas = _constraints_ok(cand_routes)

                # Polish with full VND when promising or periodically
                if time.monotonic() < deadline and (
                    (cand_feas and cand_dist < best_dist * 1.012)
                    or (iters % 25 == 0)
                    or (not best_feasible and cand_feas)
                ):
                    cand_routes = _vnd_improve(
                        cand_routes,
                        dist_int,
                        instance.demands,
                        instance.capacity,
                        neighbors,
                        deadline,
                        max_route_distance=max_route_distance,
                        use_two_opt_star=use_two_opt_star,
                    )
                    if max_vehicles is not None and len(cand_routes) > max_vehicles:
                        cand_routes = _try_reduce_fleet(
                            cand_routes, dist_int, instance.demands, instance.capacity, depot,
                            max_vehicles, max_route_distance=max_route_distance,
                        )
                    cand_dist = sum(_route_distance(r, dist_int) for r in cand_routes)
                    cand_feas = _constraints_ok(cand_routes)

                if cand_feas and first_feasible_distance == 0:
                    first_feasible_distance = cand_dist

                # SA acceptance
                accept = False
                if cand_feas and not cur_f:
                    accept = True
                elif cand_feas == cur_f:
                    delta = cand_dist - cur_d
                    if delta < 0 or rng.random() < math.exp(-delta / max(1e-9, temp)):
                        accept = True

                if accept:
                    cur_routes = cand_routes
                    cur_d = cand_dist
                    cur_f = cand_feas

                if (cand_feas and not best_feasible) or (cand_feas == best_feasible and cand_dist < best_dist):
                    best_routes = [list(r) for r in cand_routes]
                    best_dist = cand_dist
                    best_feasible = cand_feas
                    best_found_time = time.monotonic() - start_time
                    convergence.append((round(best_found_time, 3), best_dist))
                    stagnation = 0
                else:
                    stagnation += 1
                    if stagnation >= 80 and best_feasible:
                        cur_routes = [list(r) for r in best_routes]
                        cur_d = best_dist
                        cur_f = best_feasible
                        stagnation = 0

    end_time = time.monotonic()
    improvement_time = max(0.0, end_time - imp_start)
    total_time = end_time - start_time

    # Fallback to Clarke-Wright if best is infeasible while CW was feasible
    if not best_feasible and _constraints_ok(cw_routes):
        best_routes = [list(r) for r in cw_routes]
        best_dist = constructive_dist
        best_feasible = True

    # Convert internal indices to TSPLIB node IDs
    node_id_routes = [[instance.node_ids[idx] for idx in r] for r in best_routes]
    improvement_pct = (
        (constructive_dist - best_dist) / constructive_dist * 100.0
        if constructive_dist > 0
        else 0.0
    )

    if best_feasible:
        status_msg = "Feasible good-quality heuristic solution found."
    else:
        status_msg = (
            "No feasible solution satisfying all scenario constraints (e.g., fleet-size or "
            "route-length limit) was found within the time limit. This is not proof of infeasibility."
        )

    return SolveResult(
        routes=node_id_routes,
        total_distance=best_dist,
        constructive_distance=constructive_dist,
        construction_time=round(construction_time, 4),
        improvement_time=round(improvement_time, 4),
        total_time=round(total_time, 4),
        best_found_time=round(best_found_time, 4),
        improvement_pct=round(improvement_pct, 2),
        vehicles_used=len(node_id_routes),
        lower_bound_vehicles=lb_vehicles,
        convergence_history=convergence,
        feasible_under_constraints=best_feasible,
        proven_infeasible=False,
        status_message=status_msg,
        seed=seed,
        effort=effort,
        engine=engine,
        dist_matrix_time=round(dist_matrix_time, 4),
        first_feasible_distance=first_feasible_distance,
    )
