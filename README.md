# Vehicle Routing Decision-Support System (CVRP)

An interactive Streamlit decision-support application for the classical single-depot **Capacitated Vehicle Routing Problem (CVRP)**. Users upload any compatible standard TSPLIB `.vrp` file in memory, obtain independently verified feasible routing plans within a strict 30-second wall-clock optimization budget, and explore managerial what-if analyses.

---

## 1. Problem Overview & Distance Convention

- **Problem:** Serve all customers from a single central depot using homogeneous capacity-limited vehicles while minimizing total travel distance. Every customer is visited exactly once, every nonempty route starts and ends at the depot, and no route load exceeds vehicle capacity.
- **TSPLIB `EUC_2D` Distance Convention:** Every edge distance between nodes $i$ and $j$ is computed as the integer-rounded Euclidean distance:
  $$d_{ij} = \lfloor \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \rfloor$$
  All solver objectives, route distances, and independent feasibility checks use this exact integer convention, including both depot legs.
- **No External Routing Solvers:** In strict compliance with `MANDATORY_PROJECT_REQUIREMENTS.md` Section 3, no ready-made routing solvers or external optimization engines (such as PyVRP, OR-Tools, Gurobi, or CPLEX) are installed or used. All heuristics are custom-implemented in Python and NumPy.

---

## 2. Solution Methodology

The application implements three custom Python/NumPy engines accessible through the unified `solve_cvrp()` entry point:

1. **Custom SISR-SA (`sisr_sa` — Default Engine):** Slack Induction by String Removals (adjacent string and split-string ruin paired with blink-rate greedy reinsertion) combined with Simulated Annealing acceptance and Variable Neighborhood Descent (VND: intra-route 2-opt, Or-opt, inter-route Relocate, Swap, and 2-opt*) polishing.
2. **Custom ILS-VND (`ils_vnd`):** Iterated Local Search combining radial ruin-and-recreate perturbation with VND local search.
3. **Clarke-Wright Savings (`clarke_wright`):** Parallel Clarke-Wright Savings constructive heuristic serving as both the fast baseline and guaranteed feasible fallback.

### Independent Feasibility Verification
Every solution (baseline, scenario, advanced analysis, or uploaded external plan) is verified by `vrp_validator.py`, which shares no solver code or distance matrix. It recomputes integer edge distances directly from the original coordinates and checks customer coverage, duplicate visits, depot start/end, non-empty routes, capacity limits, optional fleet/route-length constraints, and exact distance matching.

### Timing Budget
Each optimization run enforces a strict monotonic wall-clock limit (default **30 seconds**, maximum **30 seconds**) that includes distance-matrix construction, neighbor preprocessing, construction, and metaheuristic search. Parsing, display, and post-run validation are timed separately.

---

## 3. 30-Second Multi-Seed Benchmark Results

Executed via `benchmark.py` using the exact same `solve_cvrp()` entry point and application defaults (30-second wall-clock cap, unrestricted homogeneous fleet, original capacity, total integer distance, seeds **42, 1, and 2**). Reference values are best-known benchmarks (not proven optima) used **strictly for post-hoc deviation reporting** (`100 × (distance − reference) ÷ reference`) and never passed to the solver.

| Instance | Engine | Best Dist | Mean Dist | Worst Dist | Veh (LB) | Mean Time (s) | Feasible | Ref | Best Dev (%) | Mean Dev (%) | Worst Dev (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| Instance_1 | `clarke_wright` | 68,975 | 68,975.00 | 68,975 | 29 (29) | 0.085 | Yes | 66154 | +4.26% | +4.26% | +4.26% |
| Instance_1 | `ils_vnd` | 67,686 | 67,738.33 | 67,817 | 29 (29) | 29.920 | Yes | 66154 | +2.32% | +2.39% | +2.51% |
| Instance_1 | `sisr_sa` | **67,388** | **67,498.00** | **67,615** | 29 (29) | 29.923 | Yes | 66154 | **+1.87%** | **+2.03%** | **+2.21%** |
| Instance_2 | `clarke_wright` | 21,716 | 21,716.00 | 21,716 | 19 (19) | 0.095 | Yes | 19712 | +10.17% | +10.17% | +10.17% |
| Instance_2 | `ils_vnd` | 20,845 | 20,881.67 | 20,903 | 19 (19) | 29.920 | Yes | 19712 | +5.75% | +5.93% | +6.04% |
| Instance_2 | `sisr_sa` | **20,751** | **20,824.00** | **20,861** | 19 (19) | 29.921 | Yes | 19712 | **+5.27%** | **+5.64%** | **+5.83%** |
| Instance_3 | `clarke_wright` | 68,622 | 68,622.00 | 68,622 | 63 (61) | 0.135 | Yes | 65449 | +4.85% | +4.85% | +4.85% |
| Instance_3 | `ils_vnd` | 67,466 | 67,621.00 | 67,864 | 63 (61) | 29.921 | Yes | 65449 | +3.08% | +3.32% | +3.69% |
| Instance_3 | `sisr_sa` | **67,197** | **67,386.67** | **67,537** | **62–63** (61) | 29.920 | Yes | 65449 | **+2.67%** | **+2.96%** | **+3.19%** |

**Default Engine Selection:** Based on the multi-seed evidence above, **`sisr_sa`** achieved the lowest best, mean, and worst total distance on all three instances (and fewer vehicles on `Instance_3`) with 100% independent feasibility and strict adherence to the 30-second budget; therefore `sisr_sa` is configured as the application default.

---

## 4. Application Features (11 Tabs)

- **Overview:** KPI cards with deltas and tooltips (total distance, vehicles vs. lower bound, wall-clock time, feasibility, utilization stats, Clarke-Wright improvement), optional reference deviation gauge, solver convergence chart, and timing breakdown.
- **Route Map:** Interactive coordinate map with prominent depot marker, high-contrast qualitative palette cycling across 60+ routes, hover details (node ID, demand, route, visit position), show/hide/highlight vehicle controls, optional visit-order labels, and optional demand-density heatmap layer.
- **Vehicle Details:** Route table (sequence, stops, distance, load, utilization, distance share), adjustable under-utilized and unusually long route flags, distance and utilization bar charts, and in-memory CSV downloads.
- **Scenarios:** Re-optimize hypothetical scenarios with levers for capacity, uniform demand change, fleet limit, max route length, excluded customers, and optional cost/CO₂ assumptions; saves named scenarios in `st.session_state` with side-by-side absolute and percentage comparisons.
- **Cost-to-Serve *(Estimate)*:** Marginal removal saving $d(\text{prev}, i) + d(i, \text{next}) - d(\text{prev}, \text{next})$ and cost per unit demand, ranked bar chart, spatial map, and one-click exclusion scenario creation.
- **Fleet Trade-off *(Estimate)*:** Approximate trade-off curve sweeping fleet limits upward from the lower bound with short per-point budgets (default 5s), marking the cost-minimizing fleet size and marginal distance saving per vehicle.
- **Demand Risk *(Estimate)*:** Vectorized Monte Carlo simulation (default 1,000 runs, seed 42) on fixed routes with truncated-at-zero normal demand variation, reporting route/plan overflow probabilities, expected excess load, riskiest routes, and one-click safety-buffer scenario creation.
- **Plan Comparison:** Upload an existing CVRPLIB `.sol` or `.csv` plan, auto-detect or confirm node ID convention, validate without repairing, and view savings with a waterfall chart and side-by-side maps.
- **Depot What-if *(Hypothetical scenario)*:** Compare current depot against custom coordinates, demand-weighted centroid, or Weiszfeld geometric median with before-and-after maps.
- **Management Insights:** Plain-English executive summary dynamically generated from all completed analyses in the session.
- **Method & Help:** Quick managerial guide, TSPLIB distance convention, algorithm overview, and limitations.

---

## 5. Privacy, Assumptions & Limitations

- **In-Memory Session Isolation:** Uploaded `.vrp`, `.sol`, and `.csv` files are processed strictly in server memory inside `st.session_state`. No user data is written to disk, logged, cached across sessions, or transmitted externally. State clears automatically when an upload is removed or replaced.
- **Heuristic Solutions:** All plans are heuristic solutions; **optimality is never claimed**. Failure to find a feasible solution under tight scenario constraints within the time limit is explicitly distinguished from proven infeasibility.
- **Estimates vs. Guaranteed Outcomes:** Cost-to-serve savings, fleet trade-off curves, Monte Carlo risk figures, and depot relocations are explicitly labeled as **Estimate** or **Hypothetical scenario** with stated assumptions and are not guaranteed operational outcomes.

---

## 6. Local Execution & Cloud Deployment

### Local Setup (Windows PowerShell)
```powershell
# Use the project-specific virtual environment explicitly
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Launch the Streamlit application
.\.venv\Scripts\python.exe -m streamlit run app.py

# Run reproducible CLI solver (no browser required)
.\.venv\Scripts\python.exe benchmark.py --file path/to/instance.vrp --time-limit 30 --seed 42

# Run automated test suite
.\.venv\Scripts\python.exe -m pytest -v tests/test_cvrp.py
```

### Streamlit Community Cloud Deployment
- **Entry point:** `app.py`
- **Dependencies:** `requirements.txt` (`streamlit`, `numpy`, `pandas`, `plotly` — all pure-Python or standard Linux-wheel packages compatible with Python 3.11–3.13 on Streamlit Community Cloud; local development environment uses Python 3.15.2).
- **Theme config:** `.streamlit/config.toml` (tracked in Git; `.streamlit/secrets.toml` is excluded).
- No local `.vrp` instance files are committed or required at runtime.
