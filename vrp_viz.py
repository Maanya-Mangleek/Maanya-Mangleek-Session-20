"""Shared Plotly visualization library for the CVRP Decision-Support System.

Uses one consistent Plotly template readable in both light and dark modes,
and a high-contrast qualitative palette that repeats sensibly across 60+ routes.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vrp_parser import CVRPInstance


# 24 high-contrast qualitative colors (distinct in light and dark themes)
ROUTE_PALETTE: list[str] = [
    "#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2",
    "#DB2777", "#65A30D", "#EA580C", "#4F46E5", "#0D9488", "#E11D48",
    "#CA8A04", "#9333EA", "#0284C7", "#16A34A", "#C2410C", "#6366F1",
    "#14B8A6", "#F43F5E", "#84CC16", "#A855F7", "#0EA5E9", "#F59E0B",
]

MARKER_SYMBOLS: list[str] = ["circle", "diamond", "square", "triangle-up"]

SHARED_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        xaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.22)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.22)", zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=25, t=48, b=40),
    )
)


def _route_style(route_idx_zero_based: int) -> tuple[str, str]:
    color = ROUTE_PALETTE[route_idx_zero_based % len(ROUTE_PALETTE)]
    symbol = MARKER_SYMBOLS[(route_idx_zero_based // len(ROUTE_PALETTE)) % len(MARKER_SYMBOLS)]
    return color, symbol


def build_deviation_gauge(
    current_distance: int,
    reference_value: int,
    title: str = "Deviation from Reference Value (%)",
) -> go.Figure:
    """Gauge showing percentage deviation 100 * (distance - ref) / ref."""
    dev_pct = 100.0 * (current_distance - reference_value) / reference_value if reference_value > 0 else 0.0
    max_axis = max(10.0, math.ceil(abs(dev_pct) * 1.4)) if (dev_pct := round(dev_pct, 2)) else 10.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=dev_pct,
            number={"suffix": "%", "valueformat": "+.2f"},
            delta={
                "reference": 0.0,
                "increasing": {"color": "#DC2626"},
                "decreasing": {"color": "#059669"},
                "suffix": "%",
            },
            title={"text": title, "font": {"size": 14}},
            gauge={
                "axis": {"range": [min(-2.0, dev_pct - 1.0), max_axis]},
                "bar": {"color": "#2563EB"},
                "steps": [
                    {"range": [min(-2.0, dev_pct - 1.0), 2.0], "color": "rgba(5,150,105,0.22)"},
                    {"range": [2.0, 5.0], "color": "rgba(217,119,6,0.22)"},
                    {"range": [5.0, max_axis], "color": "rgba(220,38,38,0.20)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": 0.0,
                },
            },
        )
    )
    fig.update_layout(template=SHARED_TEMPLATE, height=250, margin=dict(l=20, r=20, t=42, b=10))
    return fig


def build_route_map(
    instance: CVRPInstance,
    routes: list[list[int]],
    selected_vehicles: list[int] | None = None,
    highlight_vehicle: int | None = None,
    show_lines: bool = True,
    show_visit_order: bool = False,
    show_demand_heatmap: bool = False,
    title: str = "Vehicle Routes & Customer Locations",
    height: int = 600,
) -> go.Figure:
    """Interactive route map with depot marker, route highlight/filter, visit order, and demand heatmap."""
    fig = go.Figure()
    id_to_idx = instance.id_to_index
    coords = instance.coords
    demands = instance.demands
    depot_idx = instance.depot_index

    # Optional demand-density heatmap layer (fast 2D weighted contour in Cartesian space)
    if show_demand_heatmap and instance.customer_indices:
        c_idx = instance.customer_indices
        fig.add_trace(
            go.Histogram2dContour(
                x=coords[c_idx, 0],
                y=coords[c_idx, 1],
                z=demands[c_idx],
                histfunc="sum",
                colorscale="YlOrRd",
                opacity=0.35,
                showscale=True,
                colorbar=dict(title="Demand<br>Density", len=0.45, y=0.25),
                ncontours=14,
                contours=dict(showlines=False),
                hoverinfo="skip",
                name="Demand Density",
            )
        )

    all_veh_ids = list(range(1, len(routes) + 1))
    visible_set = set(selected_vehicles) if selected_vehicles is not None else set(all_veh_ids)

    for v_idx, route in enumerate(routes, start=1):
        if v_idx not in visible_set or len(route) < 3:
            continue
        color, symbol = _route_style(v_idx - 1)
        is_dimmed = highlight_vehicle is not None and v_idx != highlight_vehicle
        line_opacity = 0.14 if is_dimmed else (0.92 if highlight_vehicle == v_idx else 0.72)
        marker_opacity = 0.22 if is_dimmed else 0.95
        line_width = 3.2 if highlight_vehicle == v_idx else 1.7

        rx = [float(coords[id_to_idx[nid], 0]) for nid in route]
        ry = [float(coords[id_to_idx[nid], 1]) for nid in route]

        if show_lines:
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=ry,
                    mode="lines",
                    line=dict(color=color, width=line_width),
                    opacity=line_opacity,
                    name=f"Vehicle {v_idx}",
                    legendgroup=f"veh_{v_idx}",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        cust_nodes = route[1:-1]
        cx = [float(coords[id_to_idx[nid], 0]) for nid in cust_nodes]
        cy = [float(coords[id_to_idx[nid], 1]) for nid in cust_nodes]
        cdem = [float(demands[id_to_idx[nid]]) for nid in cust_nodes]
        positions = list(range(1, len(cust_nodes) + 1))
        hover_txt = [
            f"<b>Node {nid}</b><br>Route: Vehicle {v_idx}<br>Visit position: #{pos}<br>"
            f"Demand: {d:g}<br>Coords: ({x:g}, {y:g})"
            for nid, pos, d, x, y in zip(cust_nodes, positions, cdem, cx, cy)
        ]

        mode = "markers+text" if show_visit_order else "markers"
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode=mode,
                text=[str(p) for p in positions] if show_visit_order else None,
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(
                    color=color,
                    symbol=symbol,
                    size=9 if highlight_vehicle == v_idx else 7,
                    opacity=marker_opacity,
                    line=dict(width=0.6, color="rgba(255,255,255,0.8)"),
                ),
                name=f"Vehicle {v_idx} ({len(cust_nodes)} stops)",
                legendgroup=f"veh_{v_idx}",
                hovertext=hover_txt,
                hoverinfo="text",
            )
        )

    # Prominent depot marker on top
    fig.add_trace(
        go.Scatter(
            x=[float(coords[depot_idx, 0])],
            y=[float(coords[depot_idx, 1])],
            mode="markers+text",
            text=["DEPOT"],
            textposition="top center",
            textfont=dict(size=11, color="#DC2626"),
            marker=dict(
                symbol="star",
                size=18,
                color="#DC2626",
                line=dict(width=2, color="#FFFFFF"),
            ),
            name=f"Depot (Node {instance.depot_id})",
            hovertext=[
                f"<b>Depot (Node {instance.depot_id})</b><br>"
                f"Coords: ({float(coords[depot_idx, 0]):g}, {float(coords[depot_idx, 1]):g})"
            ],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        template=SHARED_TEMPLATE,
        title=title,
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=height,
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02, font=dict(size=10)),
    )
    return fig


def build_distance_bar_chart(
    route_stats: list[dict],
    long_multiplier: float = 1.35,
) -> go.Figure:
    """Bar chart of distance by vehicle with unusually long routes highlighted."""
    if not route_stats:
        return go.Figure()
    df = pd.DataFrame(route_stats)
    mean_d = float(df["distance"].mean())
    thresh = mean_d * long_multiplier
    colors = ["#DC2626" if d > thresh else "#2563EB" for d in df["distance"]]

    fig = go.Figure(
        go.Bar(
            x=[f"V{v}" for v in df["vehicle"]],
            y=df["distance"],
            marker_color=colors,
            hovertemplate="<b>Vehicle %{x}</b><br>Distance: %{y:,}<br><extra></extra>",
            name="Route Distance",
        )
    )
    fig.add_hline(y=mean_d, line_dash="dot", line_color="#64748B", annotation_text=f"Mean ({mean_d:,.0f})")
    fig.add_hline(
        y=thresh,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Long-route flag ({thresh:,.0f})",
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Distance by Vehicle (Unusually Long Routes Flagged in Red)",
        xaxis_title="Vehicle",
        yaxis_title="Integer Distance",
        height=360,
    )
    return fig


def build_utilization_bar_chart(
    route_stats: list[dict],
    underutil_threshold: float = 70.0,
) -> go.Figure:
    """Bar chart of capacity utilization (%) by vehicle, flagging under-utilized routes."""
    if not route_stats:
        return go.Figure()
    df = pd.DataFrame(route_stats)
    colors = ["#D97706" if u < underutil_threshold else "#059669" for u in df["utilization_pct"]]

    fig = go.Figure(
        go.Bar(
            x=[f"V{v}" for v in df["vehicle"]],
            y=df["utilization_pct"],
            marker_color=colors,
            customdata=np.stack([df["load"], df["capacity"], df["stops"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Utilization: %{y:.1f}%<br>"
                "Load: %{customdata[0]:g} / %{customdata[1]:g}<br>"
                "Stops: %{customdata[2]}<extra></extra>"
            ),
            name="Capacity Utilization",
        )
    )
    fig.add_hline(
        y=underutil_threshold,
        line_dash="dash",
        line_color="#D97706",
        annotation_text=f"Under-utilization flag ({underutil_threshold:.0f}%)",
    )
    fig.add_hline(y=100.0, line_dash="dot", line_color="#64748B")
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Capacity Utilization (%) by Vehicle",
        xaxis_title="Vehicle",
        yaxis_title="Utilization (%)",
        yaxis=dict(range=[0, 108]),
        height=360,
    )
    return fig


def build_convergence_chart(
    convergence_history: list[tuple[float, int]],
    constructive_distance: int,
    first_feasible_distance: int | None = None,
    reference_value: int | None = None,
) -> go.Figure:
    """Solver convergence chart marking first feasible solution, CW baseline, and reference value."""
    fig = go.Figure()
    if convergence_history:
        times = [p[0] for p in convergence_history]
        dists = [p[1] for p in convergence_history]
        fig.add_trace(
            go.Scatter(
                x=times,
                y=dists,
                mode="lines+markers",
                line=dict(color="#2563EB", width=2.5, shape="hv"),
                marker=dict(size=6, color="#2563EB"),
                name="Best Feasible Distance",
                hovertemplate="Time: %{x:.2f}s<br>Best Distance: %{y:,}<extra></extra>",
            )
        )
        if first_feasible_distance and first_feasible_distance > 0:
            fig.add_trace(
                go.Scatter(
                    x=[times[0]],
                    y=[first_feasible_distance],
                    mode="markers",
                    marker=dict(size=12, color="#D97706", symbol="diamond"),
                    name=f"First Feasible ({first_feasible_distance:,})",
                )
            )
    if constructive_distance > 0:
        fig.add_hline(
            y=constructive_distance,
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Clarke-Wright Baseline ({constructive_distance:,})",
        )
    if reference_value and reference_value > 0:
        fig.add_hline(
            y=reference_value,
            line_dash="dot",
            line_color="#059669",
            annotation_text=f"Reference Value ({reference_value:,})",
        )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Optimization Convergence Over Elapsed Time",
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Total Integer Distance",
        height=360,
    )
    return fig


def build_scenario_comparison_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Baseline and saved Scenarios on distance and vehicles."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    valid = comp_df[comp_df["Distance"].notna()]
    if valid.empty:
        return fig
    fig.add_trace(
        go.Bar(
            x=valid["Scenario"],
            y=valid["Distance"],
            name="Total Distance",
            marker_color="#2563EB",
            text=[f"{int(v):,}" for v in valid["Distance"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=valid["Scenario"],
            y=valid["Vehicles"],
            name="Vehicles Used",
            mode="lines+markers",
            marker=dict(size=10, color="#DC2626"),
            line=dict(color="#DC2626", width=2.5),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Baseline vs. Hypothetical Scenarios",
        height=380,
    )
    fig.update_yaxes(title_text="Total Integer Distance", secondary_y=False)
    fig.update_yaxes(title_text="Vehicles Used", secondary_y=True)
    return fig


def build_cost_to_serve_chart(cts_df: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """Ranked bar chart of top-N customers by marginal cost-to-serve per unit of demand."""
    sub = cts_df.head(top_n).copy()
    if sub.empty:
        return go.Figure()
    fig = go.Figure(
        go.Bar(
            x=[f"Node {int(n)}" for n in sub["node_id"]],
            y=sub["cost_per_unit_demand"],
            marker_color="#DC2626",
            customdata=np.stack([sub["removal_saving_dist"], sub["demand"], sub["route"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Dist Saving / Demand: %{y:.2f}<br>"
                "Removal Saving: %{customdata[0]:,} dist<br>"
                "Demand: %{customdata[1]:g}<br>Route: V%{customdata[2]:.0f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title=f"Top {len(sub)} Customers by Marginal Cost-to-Serve (Distance Saving per Unit Demand)",
        xaxis_title="Customer Node",
        yaxis_title="Marginal Distance Saving / Demand",
        height=380,
    )
    return fig


def build_cost_to_serve_map(instance: CVRPInstance, cts_df: pd.DataFrame) -> go.Figure:
    """Coordinate map with customers colored by marginal cost-to-serve per unit demand."""
    fig = go.Figure()
    if not cts_df.empty:
        fig.add_trace(
            go.Scatter(
                x=cts_df["x"],
                y=cts_df["y"],
                mode="markers",
                marker=dict(
                    size=9,
                    color=cts_df["cost_per_unit_demand"],
                    colorscale="Turbo",
                    showscale=True,
                    colorbar=dict(title="Dist Saving /<br>Demand"),
                    line=dict(width=0.5, color="rgba(255,255,255,0.7)"),
                ),
                customdata=np.stack(
                    [cts_df["node_id"], cts_df["route"], cts_df["demand"], cts_df["removal_saving_dist"], cts_df["cost_per_unit_demand"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Node %{customdata[0]:.0f}</b> (Vehicle %{customdata[1]:.0f})<br>"
                    "Demand: %{customdata[2]:g}<br>"
                    "Removal Saving: %{customdata[3]:,.0f}<br>"
                    "Cost-to-Serve (Dist/Unit): %{customdata[4]:.2f}<extra></extra>"
                ),
                name="Customers",
            )
        )
    depot_idx = instance.depot_index
    fig.add_trace(
        go.Scatter(
            x=[float(instance.coords[depot_idx, 0])],
            y=[float(instance.coords[depot_idx, 1])],
            mode="markers+text",
            text=["DEPOT"],
            textposition="top center",
            marker=dict(symbol="star", size=18, color="#DC2626", line=dict(width=2, color="#FFFFFF")),
            name="Depot",
        )
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Spatial Map Coloured by Marginal Cost-to-Serve (Estimate)",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=520,
    )
    return fig


def build_fleet_tradeoff_chart(
    ft_df: pd.DataFrame,
    best_cost_fleet: int | None = None,
    currency: str = "$",
) -> go.Figure:
    """Approximate trade-off curve of distance and optional total cost vs fleet limit."""
    feas = ft_df[ft_df["feasible"] & ft_df["distance"].notna()]
    has_cost = "total_cost" in feas.columns and feas["total_cost"].notna().any()
    fig = make_subplots(specs=[[{"secondary_y": has_cost}]])
    if feas.empty:
        return fig

    fig.add_trace(
        go.Scatter(
            x=feas["fleet_limit"],
            y=feas["distance"],
            mode="lines+markers",
            name="Total Distance (approx.)",
            line=dict(color="#2563EB", width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=False,
    )
    if has_cost:
        fig.add_trace(
            go.Scatter(
                x=feas["fleet_limit"],
                y=feas["total_cost"],
                mode="lines+markers",
                name=f"Total Cost ({currency}, approx.)",
                line=dict(color="#059669", width=2.5, dash="dash"),
                marker=dict(size=8, symbol="diamond"),
            ),
            secondary_y=True,
        )
        if best_cost_fleet is not None:
            best_row = feas[feas["fleet_limit"] == best_cost_fleet].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[best_cost_fleet],
                    y=[best_row["total_cost"]],
                    mode="markers+text",
                    text=[f"Min Cost (K={best_cost_fleet})"],
                    textposition="top center",
                    marker=dict(size=14, color="#DC2626", symbol="star"),
                    name="Cost-Minimizing Fleet",
                ),
                secondary_y=True,
            )

    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Approximate Fleet Size Trade-off Curve (Estimate)",
        xaxis_title="Fleet Size Limit (Vehicles)",
        height=400,
    )
    fig.update_yaxes(title_text="Total Integer Distance", secondary_y=False)
    if has_cost:
        fig.update_yaxes(title_text=f"Estimated Total Cost ({currency})", secondary_y=True)
    return fig


def build_demand_risk_chart(risk_df: pd.DataFrame) -> go.Figure:
    """Bar chart of route overflow probability (%) and expected excess load."""
    if risk_df.empty:
        return go.Figure()
    top = risk_df.head(30)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=[f"V{int(v)}" for v in top["vehicle"]],
            y=top["overflow_prob_pct"],
            name="Overflow Probability (%)",
            marker_color="#DC2626",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[f"V{int(v)}" for v in top["vehicle"]],
            y=top["expected_excess_load"],
            name="Expected Excess Load",
            mode="lines+markers",
            marker=dict(size=7, color="#D97706"),
            line=dict(color="#D97706", width=2),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title="Route Capacity Overflow Risk (Monte Carlo Estimate — Top 30 Riskiest Routes)",
        xaxis_title="Vehicle",
        height=380,
    )
    fig.update_yaxes(title_text="Overflow Probability (%)", secondary_y=False, range=[0, 105])
    fig.update_yaxes(title_text="Expected Excess Load (units)", secondary_y=True)
    return fig


def build_plan_comparison_waterfall(
    ext_distance: int,
    opt_distance: int,
    metric_label: str = "Total Distance",
) -> go.Figure:
    """Waterfall chart showing savings from external plan to optimized plan."""
    delta = opt_distance - ext_distance
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "total"],
            x=["Uploaded External Plan", "Optimization Change", "Optimized Plan"],
            y=[ext_distance, delta, opt_distance],
            text=[f"{ext_distance:,.0f}", f"{delta:+,.0f}", f"{opt_distance:,.0f}"],
            textposition="outside",
            decreasing={"marker": {"color": "#059669"}},
            increasing={"marker": {"color": "#DC2626"}},
            totals={"marker": {"color": "#2563EB"}},
        )
    )
    fig.update_layout(
        template=SHARED_TEMPLATE,
        title=f"Plan Comparison Waterfall — {metric_label}",
        yaxis_title=metric_label,
        height=370,
    )
    return fig
