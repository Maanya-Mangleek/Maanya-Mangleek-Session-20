"""TSPLIB CVRP (.vrp) parser and scenario instance builder."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
import numpy as np


class VRPParseError(ValueError):
    """Raised when an uploaded .vrp file is invalid or unsupported."""


@dataclass
class CVRPInstance:
    """In-memory representation of a single-depot CVRP instance."""

    name: str
    problem_type: str
    dimension: int
    edge_weight_type: str
    capacity: float
    node_ids: list[int]
    coords: np.ndarray  # shape (N, 2), float64
    demands: np.ndarray  # shape (N,), float64
    depot_index: int
    depot_id: int
    customer_indices: list[int]
    id_to_index: dict[int, int]
    optional_headers: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    formatting_notes: list[str] = field(default_factory=list)
    parse_time: float = 0.0

    @property
    def num_customers(self) -> int:
        return len(self.customer_indices)

    @property
    def total_demand(self) -> float:
        return float(np.sum(self.demands[self.customer_indices]))

    @property
    def min_vehicles_lb(self) -> int:
        if self.capacity <= 0:
            return 0
        return int(math.ceil(self.total_demand / self.capacity))


_SECTION_KEYWORDS = {
    "NODE_COORD_SECTION",
    "DEMAND_SECTION",
    "DEPOT_SECTION",
    "EOF",
}


def parse_vrp_bytes(raw_bytes: bytes, filename: str = "uploaded.vrp") -> CVRPInstance:
    """Parse and validate a TSPLIB CVRP .vrp file from raw bytes in memory."""
    t0 = time.monotonic()
    if not filename.lower().endswith(".vrp"):
        raise VRPParseError(
            f"Unsupported file type for '{filename}'. Please upload a standard TSPLIB '.vrp' file."
        )
    if not raw_bytes or not raw_bytes.strip():
        raise VRPParseError("The uploaded file is empty.")

    # Reject binary / non-text files (e.g., null bytes or excessive control characters)
    if b"\x00" in raw_bytes:
        raise VRPParseError(
            "The uploaded file appears to be a binary (non-text) file. Please upload a plain-text TSPLIB '.vrp' file."
        )
    sample_bytes = raw_bytes[:4096]
    non_text_count = sum(
        1 for b in sample_bytes if b < 32 and b not in (9, 10, 13)
    )
    if len(sample_bytes) > 0 and (non_text_count / len(sample_bytes)) > 0.05:
        raise VRPParseError(
            "The uploaded file contains non-text binary data. Please upload a plain-text TSPLIB '.vrp' file."
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise VRPParseError("The uploaded file could not be decoded as text.") from exc

    formatting_notes: list[str] = []
    if b"\r\n" in raw_bytes:
        formatting_notes.append("Windows CRLF line endings")
    if b"\t" in raw_bytes:
        formatting_notes.append("Tab-delimited fields")

    lines = text.splitlines()
    if any(line != line.rstrip() for line in lines):
        formatting_notes.append("Trailing whitespace")

    headers: dict[str, str] = {}
    coord_rows: list[tuple[int, float, float]] = []
    demand_rows: list[tuple[int, float]] = []
    depot_ids_raw: list[int] = []
    seen_sections: set[str] = set()
    current_section: str | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        upper_token = stripped.split()[0].upper()
        if upper_token in _SECTION_KEYWORDS and len(stripped.split()) == 1:
            if upper_token == "EOF":
                break
            current_section = upper_token
            seen_sections.add(upper_token)
            continue

        if current_section is None:
            if ":" in stripped:
                key, val = stripped.split(":", 1)
                headers[key.strip().upper()] = val.strip()
            else:
                parts = stripped.split(None, 1)
                headers[parts[0].strip().upper()] = parts[1].strip() if len(parts) > 1 else ""
        elif current_section == "NODE_COORD_SECTION":
            parts = stripped.split()
            if len(parts) < 3:
                raise VRPParseError(
                    f"Malformed coordinate row on line {line_no}: expected 'node_id x y', got '{stripped}'."
                )
            try:
                node_id = int(parts[0])
                x_val = float(parts[1])
                y_val = float(parts[2])
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-numeric node ID or coordinate on line {line_no}: '{stripped}'."
                ) from exc
            if not (math.isfinite(x_val) and math.isfinite(y_val)):
                raise VRPParseError(f"Non-finite coordinate on line {line_no}: '{stripped}'.")
            coord_rows.append((node_id, x_val, y_val))
        elif current_section == "DEMAND_SECTION":
            parts = stripped.split()
            if len(parts) < 2:
                raise VRPParseError(
                    f"Malformed demand row on line {line_no}: expected 'node_id demand', got '{stripped}'."
                )
            try:
                node_id = int(parts[0])
                demand_val = float(parts[1])
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-numeric node ID or demand on line {line_no}: '{stripped}'."
                ) from exc
            if not math.isfinite(demand_val):
                raise VRPParseError(f"Non-finite demand on line {line_no}: '{stripped}'.")
            demand_rows.append((node_id, demand_val))
        elif current_section == "DEPOT_SECTION":
            parts = stripped.split()
            try:
                val = int(parts[0])
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-numeric depot ID on line {line_no}: '{stripped}'."
                ) from exc
            if val == -1:
                current_section = None
                continue
            depot_ids_raw.append(val)

    # Validate required headers
    problem_type = headers.get("TYPE", "").upper()
    if problem_type and problem_type != "CVRP":
        raise VRPParseError(
            f"Unsupported problem TYPE '{headers.get('TYPE')}'. Only single-depot 'CVRP' is supported."
        )

    if "DIMENSION" not in headers:
        raise VRPParseError("Missing required header field 'DIMENSION'.")
    try:
        dimension = int(headers["DIMENSION"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid DIMENSION '{headers['DIMENSION']}': must be an integer.") from exc
    if dimension < 2:
        raise VRPParseError(f"Invalid DIMENSION {dimension}: must be at least 2 (1 depot + 1 customer).")

    if "CAPACITY" not in headers:
        raise VRPParseError("Missing required header field 'CAPACITY'.")
    try:
        capacity = float(headers["CAPACITY"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid CAPACITY '{headers['CAPACITY']}': must be numeric.") from exc
    if not math.isfinite(capacity) or capacity <= 0:
        raise VRPParseError(f"Invalid CAPACITY {capacity}: must be greater than 0.")

    edge_weight_type = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if not edge_weight_type:
        raise VRPParseError("Missing required header field 'EDGE_WEIGHT_TYPE'.")
    if edge_weight_type != "EUC_2D":
        raise VRPParseError(
            f"Unsupported EDGE_WEIGHT_TYPE '{headers.get('EDGE_WEIGHT_TYPE')}'. "
            "Only 'EUC_2D' (2D Euclidean distance rounded to nearest integer) is supported."
        )

    # Validate required sections
    for req_sec in ("NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"):
        if req_sec not in seen_sections:
            raise VRPParseError(f"Missing required section '{req_sec}'.")

    if len(coord_rows) != dimension:
        raise VRPParseError(
            f"Node count mismatch in NODE_COORD_SECTION: expected DIMENSION={dimension}, found {len(coord_rows)}."
        )
    if len(demand_rows) != dimension:
        raise VRPParseError(
            f"Node count mismatch in DEMAND_SECTION: expected DIMENSION={dimension}, found {len(demand_rows)}."
        )

    # Check duplicate/missing node IDs
    coord_ids = [r[0] for r in coord_rows]
    if len(set(coord_ids)) != len(coord_ids):
        raise VRPParseError("Duplicate node IDs found in NODE_COORD_SECTION.")

    demand_ids = [r[0] for r in demand_rows]
    if len(set(demand_ids)) != len(demand_ids):
        raise VRPParseError("Duplicate node IDs found in DEMAND_SECTION.")

    if set(coord_ids) != set(demand_ids):
        missing_in_demands = sorted(set(coord_ids) - set(demand_ids))[:5]
        extra_in_demands = sorted(set(demand_ids) - set(coord_ids))[:5]
        raise VRPParseError(
            f"Node IDs in DEMAND_SECTION do not match NODE_COORD_SECTION "
            f"(missing: {missing_in_demands}, extra: {extra_in_demands})."
        )

    # Validate depot
    if not depot_ids_raw:
        raise VRPParseError("DEPOT_SECTION does not specify a depot node ID.")
    if len(depot_ids_raw) > 1:
        raise VRPParseError(
            f"Multiple depots found ({depot_ids_raw}). Only single-depot CVRP instances are supported."
        )
    depot_id = depot_ids_raw[0]
    id_to_index = {nid: idx for idx, nid in enumerate(coord_ids)}
    if depot_id not in id_to_index:
        raise VRPParseError(f"Depot node ID {depot_id} is not present in NODE_COORD_SECTION.")
    depot_index = id_to_index[depot_id]

    coords = np.array([(r[1], r[2]) for r in coord_rows], dtype=np.float64)
    demand_map = {nid: val for nid, val in demand_rows}
    demands = np.array([demand_map[nid] for nid in coord_ids], dtype=np.float64)

    # Validate demands
    neg_ids = [coord_ids[i] for i, d in enumerate(demands) if d < 0]
    if neg_ids:
        raise VRPParseError(f"Negative demand(s) found for node ID(s): {neg_ids[:10]}.")

    warnings: list[str] = []
    if demands[depot_index] != 0:
        warnings.append(
            f"Depot node {depot_id} has non-zero demand ({demands[depot_index]}); treated as 0 for routing."
        )
        demands[depot_index] = 0.0

    customer_indices = [i for i in range(dimension) if i != depot_index]
    over_cap = [
        (coord_ids[i], float(demands[i]))
        for i in customer_indices
        if demands[i] > capacity
    ]
    if over_cap:
        sample = ", ".join(f"node {nid} (demand {d:g})" for nid, d in over_cap[:5])
        raise VRPParseError(
            f"Proven infeasible: {len(over_cap)} customer(s) have demand exceeding "
            f"vehicle capacity ({capacity:g}): {sample}."
        )

    known_keys = {"NAME", "TYPE", "DIMENSION", "EDGE_WEIGHT_TYPE", "CAPACITY"}
    optional_headers = {k: v for k, v in headers.items() if k not in known_keys}

    return CVRPInstance(
        name=headers.get("NAME", filename),
        problem_type=problem_type or "CVRP",
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        node_ids=coord_ids,
        coords=coords,
        demands=demands,
        depot_index=depot_index,
        depot_id=depot_id,
        customer_indices=customer_indices,
        id_to_index=id_to_index,
        optional_headers=optional_headers,
        warnings=warnings,
        formatting_notes=formatting_notes,
        parse_time=round(time.monotonic() - t0, 4),
    )


def compute_distance_matrices(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute TSPLIB EUC_2D integer distance matrix and unrounded Euclidean distance matrix."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist_float = np.hypot(diff[:, :, 0], diff[:, :, 1])
    dist_int = np.floor(dist_float + 0.5).astype(np.int64)
    np.fill_diagonal(dist_int, 0)
    np.fill_diagonal(dist_float, 0.0)
    return dist_int, dist_float


def build_scenario_instance(
    base: CVRPInstance,
    capacity: float,
    demand_scale_pct: float = 0.0,
    excluded_customer_ids: set[int] | None = None,
    customer_demand_overrides: dict[int, float] | None = None,
    depot_coords: tuple[float, float] | None = None,
) -> CVRPInstance:
    """Create an in-memory modified CVRPInstance for scenario analysis."""
    if capacity <= 0 or not math.isfinite(capacity):
        raise VRPParseError(f"Scenario capacity must be positive, got {capacity}.")

    excluded = excluded_customer_ids or set()
    overrides = customer_demand_overrides or {}

    kept_indices = [
        i for i in range(base.dimension)
        if i == base.depot_index or base.node_ids[i] not in excluded
    ]
    if len(kept_indices) < 2:
        raise VRPParseError("Scenario leaves fewer than 1 customer after exclusions.")

    new_node_ids = [base.node_ids[i] for i in kept_indices]
    new_coords = base.coords[kept_indices].copy()
    new_demands = base.demands[kept_indices].copy()

    scale_factor = 1.0 + demand_scale_pct / 100.0
    if scale_factor < 0:
        raise VRPParseError("Demand scaling cannot produce negative demands.")

    new_id_to_index = {nid: idx for idx, nid in enumerate(new_node_ids)}
    new_depot_index = new_id_to_index[base.depot_id]
    if depot_coords is not None:
        dx, dy = float(depot_coords[0]), float(depot_coords[1])
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise VRPParseError("Scenario depot coordinates must be finite numbers.")
        new_coords[new_depot_index, 0] = dx
        new_coords[new_depot_index, 1] = dy
    new_customer_indices = [i for i in range(len(new_node_ids)) if i != new_depot_index]

    for idx in new_customer_indices:
        nid = new_node_ids[idx]
        if nid in overrides:
            new_demands[idx] = float(overrides[nid])
        else:
            new_demands[idx] = round(float(new_demands[idx]) * scale_factor, 4)
        if new_demands[idx] < 0:
            raise VRPParseError(f"Customer {nid} has negative demand ({new_demands[idx]}) in scenario.")

    over_cap = [
        (new_node_ids[i], float(new_demands[i]))
        for i in new_customer_indices
        if new_demands[i] > capacity
    ]
    if over_cap:
        sample = ", ".join(f"node {nid} (demand {d:g})" for nid, d in over_cap[:5])
        raise VRPParseError(
            f"Proven infeasible: {len(over_cap)} customer(s) have demand exceeding "
            f"scenario vehicle capacity ({capacity:g}): {sample}."
        )

    return CVRPInstance(
        name=base.name,
        problem_type=base.problem_type,
        dimension=len(new_node_ids),
        edge_weight_type=base.edge_weight_type,
        capacity=float(capacity),
        node_ids=new_node_ids,
        coords=new_coords,
        demands=new_demands,
        depot_index=new_depot_index,
        depot_id=base.depot_id,
        customer_indices=new_customer_indices,
        id_to_index=new_id_to_index,
        optional_headers=dict(base.optional_headers),
        warnings=list(base.warnings),
        formatting_notes=list(base.formatting_notes),
    )
