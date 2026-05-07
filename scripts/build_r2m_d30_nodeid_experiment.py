#!/usr/bin/env python3
"""Build stable r2m_d30 experiments using explicit node-id interventions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_portland_event_cases import prescribed_elevations  # noqa: E402
from scripts.build_r2m_d30_solution_experiment import (  # noqa: E402
    BACKGROUND_N,
    BASE_NAME,
    DEFAULT_CASE_DIR,
    DEFAULT_MANNING_RASTER,
    LIQUID_BOUNDARY_COUNT,
    POROUS_N,
    SOURCE_RUN_ID,
    TIME_STEP_SECONDS,
    copy_required_inputs,
    experiment_tag,
    nodes_as_arrays,
    project_path,
    read_nodes,
    rel_to_case,
    rel_to_project,
    require,
    sample_manning_raster,
    write_affected_outputs,
    write_geometry_from_rows,
    write_nodes,
)
from scripts.build_r2m_d30_staged_experiment import (  # noqa: E402
    DEFAULT_NOAA_CSVS,
    STAGES,
    load_noaa_series,
    parse_time,
    write_manifest,
    write_stage_case,
    write_stage_lqd,
)


DEFAULT_NODE_SURGE_GATE = PROJECT_ROOT / "data" / "raw" / "roi" / "node_id_surge_gate"
DEFAULT_NODE_WALL = PROJECT_ROOT / "data" / "raw" / "roi" / "node_id_wall"
DEFAULT_NODE_POROUS = PROJECT_ROOT / "data" / "raw" / "roi" / "node_id_porous_bw"

EVENTS_24H = [
    {
        "event_id": "jan10_2024",
        "tag": "j10",
        "run_id": "20240110c4",
        "source_cas": "p2wet_d30_noaa_20240110c4_sp.cas",
        "source_lqd": "p2wet_d30_ev_20240110c4.lqd",
    },
    {
        "event_id": "jan13_2024",
        "tag": "j13",
        "run_id": "20240113c4",
        "source_cas": "p2wet_d30_noaa_20240113c4_sp.cas",
        "source_lqd": "p2wet_d30_ev_20240113c4.lqd",
    },
]

SLR_INCHES = {
    2026: 0.006,
    2030: 0.101,
    2050: 0.574,
    2080: 1.285,
    2100: 1.758,
}

SCENARIOS = [
    {
        "scenario": "baseline",
        "code": "b",
        "uses_elevated": False,
        "uses_porous": False,
        "description": "No protection.",
    },
    {
        "scenario": "surge_gate",
        "code": "g",
        "uses_elevated": True,
        "uses_porous": False,
        "description": "Wall plus surge gate elevated as a closed barrier.",
    },
    {
        "scenario": "porous_bw",
        "code": "p",
        "uses_elevated": False,
        "uses_porous": True,
        "description": "Porous breakwater nodes assigned high Manning n.",
    },
    {
        "scenario": "combined",
        "code": "c",
        "uses_elevated": True,
        "uses_porous": True,
        "description": "Wall plus surge gate plus porous breakwater.",
    },
]


def read_node_id_file(path: Path) -> list[int]:
    """Read a node-id list and return a de-duplicated, sorted set of ids."""
    require(path, "node-id file")
    ids: list[int] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        ids.extend(int(value) for value in re.findall(r"\b\d+\b", line))
    return sorted(set(ids))


def validate_node_ids(ids: list[int], *, npoin: int, label: str) -> None:
    """Reject node IDs that fall outside the mesh point range."""
    bad = [node_id for node_id in ids if node_id < 1 or node_id > npoin]
    if bad:
        raise SystemExit(f"{label} has node IDs outside 1..{npoin}: {bad[:20]}")


def node_mask(node_ids: list[int], *, npoin: int) -> np.ndarray:
    """Build a boolean mask for the requested node IDs."""
    mask = np.zeros(npoin, dtype=bool)
    for node_id in node_ids:
        mask[node_id - 1] = True
    return mask


def read_zone_ids(path: Path, *, npoin: int) -> np.ndarray:
    """Load a friction-zone map and validate that every node is assigned."""
    zone_ids = np.zeros(npoin, dtype=np.int32)
    with path.open(encoding="utf-8") as src:
        for raw in src:
            parts = raw.split()
            if len(parts) < 2:
                continue
            try:
                node_id = int(parts[0])
                zone_id = int(parts[1])
            except ValueError:
                continue
            if 1 <= node_id <= npoin:
                zone_ids[node_id - 1] = zone_id
    if np.any(zone_ids == 0):
        missing = int(np.count_nonzero(zone_ids == 0))
        raise SystemExit(f"{path} does not assign friction zones to {missing} nodes")
    return zone_ids


def write_node_sets_summary(path: Path, *, gate_ids: list[int], wall_ids: list[int], porous_ids: list[int]) -> None:
    """Write a compact CSV summary of the three intervention node sets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, ids in [("surge_gate", gate_ids), ("wall", wall_ids), ("porous_bw", porous_ids)]:
        for node_id in ids:
            rows.append({"group": group, "node_id": node_id})
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=["group", "node_id"])
        writer.writeheader()
        writer.writerows(rows)


def write_uniform_friction(
    *,
    case_dir: Path,
    file_tag: str,
    porous_mask: np.ndarray,
    background_n: float,
    porous_n: float,
) -> tuple[Path, Path, int]:
    """Write a uniform friction map with an optional porous override."""
    out_dir = case_dir / "generated" / "fr"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_file = out_dir / f"{file_tag}.bfr"
    friction_table = out_dir / f"{file_tag}.tbl"
    with zones_file.open("w", encoding="utf-8") as dst:
        for node_number, is_porous in enumerate(porous_mask, start=1):
            dst.write(f"{node_number} {900 if bool(is_porous) else 100}\n")
    friction_table.write_text(
        "\n".join(
            [
                "* Uniform background plus explicit porous node override.",
                "* no      typeB  rB       typeV",
                f"{100:<8d} MANN   {background_n:.6f} NULL",
                f"{900:<8d} MANN   {porous_n:.6f} NULL",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return friction_table, zones_file, 2


def write_spatial_friction(
    *,
    case_dir: Path,
    file_tag: str,
    manning_values: np.ndarray,
    porous_mask: np.ndarray,
    porous_n: float,
    bin_size: float = 0.001,
) -> tuple[Path, Path, int]:
    """Write a spatial Manning map with an optional porous override."""
    out_dir = case_dir / "generated" / "fr"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_file = out_dir / f"{file_tag}.bfr"
    friction_table = out_dir / f"{file_tag}.tbl"

    rounded = np.round(manning_values / bin_size) * bin_size
    rounded = np.where(np.isfinite(rounded) & (rounded > 0.0), rounded, BACKGROUND_N)
    unique_n = sorted(float(value) for value in np.unique(rounded))
    zone_for_n = {value: 1000 + idx for idx, value in enumerate(unique_n)}
    node_zones = np.asarray([zone_for_n[float(value)] for value in rounded], dtype=int)
    if porous_mask.any():
        node_zones[porous_mask] = 900

    with zones_file.open("w", encoding="utf-8") as dst:
        for node_number, zone_id in enumerate(node_zones, start=1):
            dst.write(f"{node_number} {int(zone_id)}\n")

    lines = [
        "* Spatial Manning plus explicit porous node override.",
        "* no      typeB  rB       typeV",
    ]
    if porous_mask.any():
        lines.append(f"{900:<8d} MANN   {porous_n:.6f} NULL")
    for value in unique_n:
        lines.append(f"{zone_for_n[value]:<8d} MANN   {value:.6f} NULL")
    lines.append("END")
    friction_table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return friction_table, zones_file, len(set(node_zones.tolist()))


def parse_lqd_rows(path: Path) -> list[tuple[float, float]]:
    """Read numeric rows from a TELEMAC liquid-boundary file."""
    require(path, "source LQD")
    rows: list[tuple[float, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        try:
            t = float(parts[0])
            level = float(parts[1])
        except (ValueError, IndexError):
            continue
        rows.append((t, level))
    if len(rows) < 2:
        raise SystemExit(f"Not enough numeric LQD rows in {path}")
    return rows


def write_lqd_from_rows(
    *,
    rows: list[tuple[float, float]],
    target: Path,
    boundary_count: int,
    delta_m: float = 0.0,
    comment: str = "",
) -> tuple[float, float]:
    """Write a liquid-boundary file from time/value rows."""
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"SL({idx})" for idx in range(1, boundary_count + 1)]
    lines = [
        "# TELEMAC-2D liquid-boundary file generated for node-id experiment.",
    ]
    if comment:
        lines.append(f"# {comment}")
    if delta_m:
        lines.append(f"# sea_level_delta_m: {delta_m:.6f}")
    lines.extend(
        [
            "        T       " + "       ".join(columns),
            "        s       " + "       ".join(["m"] * boundary_count),
        ]
    )
    for t, level in rows:
        shifted = level + delta_m
        values = "       ".join([f"{shifted:.6f}"] * boundary_count)
        lines.append(f"{int(round(t))}       {values}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows[0][1] + delta_m, rows[-1][0]


def write_noaa_lqd_with_delta(
    *,
    series: list[tuple[Any, float]],
    start: Any,
    end: Any,
    target: Path,
    boundary_count: int,
    delta_m: float = 0.0,
    comment: str = "",
) -> tuple[float, int]:
    """Write NOAA forcing with a constant sea-level-rise offset."""
    rows = [(dt, level) for dt, level in series if start <= dt <= end]
    if len(rows) < 2:
        raise SystemExit(f"Not enough NOAA samples for {start.isoformat()} to {end.isoformat()}")
    if rows[0][0] != start:
        raise SystemExit(f"NOAA forcing does not start exactly at {start.isoformat()}: first={rows[0][0]}")
    if rows[-1][0] != end:
        raise SystemExit(f"NOAA forcing does not end exactly at {end.isoformat()}: last={rows[-1][0]}")

    target.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"SL({idx})" for idx in range(1, boundary_count + 1)]
    lines = [
        "# TELEMAC-2D liquid-boundary file generated for node-id SLR experiment.",
        f"# stage_start_utc: {start.isoformat().replace('+00:00', 'Z')}",
        f"# stage_end_utc: {end.isoformat().replace('+00:00', 'Z')}",
    ]
    if comment:
        lines.append(f"# {comment}")
    if delta_m:
        lines.append(f"# sea_level_delta_m: {delta_m:.6f}")
    lines.extend(
        [
            "        T       " + "       ".join(columns),
            "        s       " + "       ".join(["m"] * boundary_count),
        ]
    )
    for dt, level in rows:
        sec = int(round((dt - start).total_seconds()))
        shifted = level + delta_m
        values = "       ".join([f"{shifted:.6f}"] * boundary_count)
        lines.append(f"{sec}       {values}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows[0][1] + delta_m, int(round((end - start).total_seconds()))


def event_source(source_case_dir: Path, run_id: str) -> tuple[Path, Path]:
    """Return the stable CAS and LQD files for a given January event run."""
    return (
        source_case_dir / f"p2wet_d30_noaa_{run_id}_sp.cas",
        source_case_dir / f"p2wet_d30_ev_{run_id}.lqd",
    )


def build_case_row(
    *,
    exp_id: str,
    exp_root: Path,
    case_dir: Path,
    source_cas: Path,
    event_id: str,
    run_id: str,
    scenario: dict[str, Any],
    tag: str,
    lqd_path: Path,
    first_level: float,
    duration_seconds: float,
    geometry: Path,
    boundary_cli: Path,
    friction: tuple[Path, Path, int] | None,
    job_index: int,
    previous_slf: str = "",
    start_utc: str = "",
    end_utc: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one manifest row and write the matching steering file."""
    code = scenario["code"]
    scenario_name = scenario["scenario"]
    exp_tag = experiment_tag(exp_id)
    stage_cas = f"{exp_tag}{code}_{tag}.cas"
    stage_slf = f"r2d_{exp_tag}{code}_{tag}.slf"
    nsteps = int(round(duration_seconds / TIME_STEP_SECONDS))
    write_stage_case(
        source_cas=source_cas,
        target_cas=case_dir / stage_cas,
        title=f"{exp_id} {scenario_name} {tag}",
        geometry=geometry,
        boundary_cli=boundary_cli,
        lqd_file=lqd_path,
        result_name=stage_slf,
        previous_result_name=previous_slf or None,
        nsteps=nsteps,
        level=first_level,
        prescribed_elevations_text=prescribed_elevations(first_level, LIQUID_BOUNDARY_COUNT),
        case_dir=case_dir,
        friction=friction,
    )
    archive_dir = exp_root / "runs" / f"{job_index:03d}_{event_id}_{scenario_name}"
    row: dict[str, Any] = {
        "job_index": job_index,
        "event_id": event_id,
        "run_id": run_id,
        "stage_id": tag,
        "stage_label": tag,
        "scenario": scenario_name,
        "scenario_code": code,
        "calibration_base": "r2m_d30_jan13_2024_20240113c4",
        "source_run_id": SOURCE_RUN_ID,
        "case_dir": rel_to_project(case_dir),
        "case_subdir": rel_to_project(case_dir),
        "stage_cas": stage_cas,
        "stage_lqd": rel_to_project(lqd_path),
        "stage_duration_seconds": int(round(duration_seconds)),
        "stage_nsteps": nsteps,
        "geometry": rel_to_project(geometry),
        "boundary_cli": rel_to_project(boundary_cli),
        "friction_table": rel_to_project(friction[0]) if friction else "",
        "zones_file": rel_to_project(friction[1]) if friction else "",
        "previous_slf": rel_to_project(case_dir / previous_slf) if previous_slf else "",
        "stage_slf": rel_to_project(case_dir / stage_slf),
        "event_slf": rel_to_project(case_dir / stage_slf),
        "archive_dir": rel_to_project(archive_dir),
        "start_utc": start_utc,
        "end_utc": end_utc,
    }
    if extra:
        row.update(extra)
    return row


def build_experiment(args: argparse.Namespace) -> None:
    """Build the full node-id experiment bundle."""
    exp_id = args.exp_id
    exp_root = project_path(args.exp_root).resolve()
    source_case_dir = project_path(args.source_case_dir).resolve()
    case_dir = exp_root / "telemac_case"
    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "logs").mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    copy_required_inputs(source_case_dir, case_dir)

    node_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_nodes.csv"
    triangle_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_triangles.csv"
    perimeter_csv = case_dir / "generated" / f"{BASE_NAME}_boundary_perimeter.csv"
    base_geometry = case_dir / "generated" / f"geo_{BASE_NAME}.slf"
    boundary_cli = case_dir / "generated" / f"geo_{BASE_NAME}_c4.cli"
    # Load the shared mesh tables once, then derive all node-intervention masks.
    rows = read_nodes(node_csv)
    _, _, zs = nodes_as_arrays(rows)
    npoin = len(rows)

    gate_ids = read_node_id_file(project_path(args.node_surge_gate))
    wall_ids = read_node_id_file(project_path(args.node_wall))
    porous_ids = read_node_id_file(project_path(args.node_porous_bw))
    for label, ids in [("surge_gate", gate_ids), ("wall", wall_ids), ("porous_bw", porous_ids)]:
        validate_node_ids(ids, npoin=npoin, label=label)

    elevated_mask = node_mask(sorted(set(gate_ids) | set(wall_ids)), npoin=npoin)
    porous_mask = node_mask(porous_ids, npoin=npoin) & ~elevated_mask
    crest_m = args.crest_elevation_ft * 0.3048
    final_z = zs.copy()
    final_z[elevated_mask] = np.maximum(final_z[elevated_mask], crest_m)
    elevated_rows = [dict(row, z_dem=float(z_value)) for row, z_value in zip(rows, final_z)]
    exp_tag = experiment_tag(exp_id)
    elevated_geometry = case_dir / "generated" / f"geo_{exp_tag}g.slf"
    write_geometry_from_rows(
        rows=elevated_rows,
        triangle_csv=triangle_csv,
        perimeter_csv=perimeter_csv,
        output_slf=elevated_geometry,
        title=f"{exp_id.upper()} NODE-ID ELEVATED GEOMETRY",
    )
    write_nodes(case_dir / "generated" / f"{exp_tag}g_nodes.csv", elevated_rows)
    write_affected_outputs(
        exp_root=exp_root,
        rows=rows,
        final_z=final_z,
        gate_mask=node_mask(gate_ids, npoin=npoin),
        wall_mask=node_mask(wall_ids, npoin=npoin),
        porous_mask=porous_mask,
    )
    write_node_sets_summary(
        exp_root / "preprocessing" / "node_id_solution_sets.csv",
        gate_ids=gate_ids,
        wall_ids=wall_ids,
        porous_ids=porous_ids,
    )

    manning_stats: dict[str, Any] = {"mode": args.manning_mode}
    manning_values: np.ndarray | None = None
    # Build the friction maps from the raster when the user requests it.
    if args.manning_mode == "spatial":
        require(project_path(args.manning_raster), "Manning raster")
        manning_values = sample_manning_raster(
            nodes=rows,
            raster_path=project_path(args.manning_raster),
            fallback_n=args.manning_fallback_n,
        )
        manning_stats.update(
            {
                "raster": rel_to_project(project_path(args.manning_raster)),
                "min": float(np.nanmin(manning_values)),
                "max": float(np.nanmax(manning_values)),
                "mean": float(np.nanmean(manning_values)),
            }
        )
    else:
        manning_stats.update({"background_n": BACKGROUND_N, "porous_n": args.manning_n_porous})

    # Build one friction map per scenario so the manifest stays self-contained.
    friction_by_scenario: dict[str, tuple[Path, Path, int] | None] = {}
    for scenario in SCENARIOS:
        scenario_name = scenario["scenario"]
        file_tag = f"{exp_tag}{scenario['code']}"
        scenario_porous_mask = porous_mask if scenario["uses_porous"] else np.zeros(npoin, dtype=bool)
        if args.manning_mode == "spatial":
            assert manning_values is not None
            friction_by_scenario[scenario_name] = write_spatial_friction(
                case_dir=case_dir,
                file_tag=file_tag,
                manning_values=manning_values,
                porous_mask=scenario_porous_mask,
                porous_n=args.manning_n_porous,
            )
        elif scenario["uses_porous"]:
            friction_by_scenario[scenario_name] = write_uniform_friction(
                case_dir=case_dir,
                file_tag=file_tag,
                porous_mask=scenario_porous_mask,
                background_n=BACKGROUND_N,
                porous_n=args.manning_n_porous,
            )
        else:
            friction_by_scenario[scenario_name] = None

    # Write a scenario-specific geometry for each protection combination.
    geometry_by_scenario: dict[str, Path] = {}
    for scenario in SCENARIOS:
        scenario_name = scenario["scenario"]
        geom_rows = elevated_rows if scenario["uses_elevated"] else rows
        friction = friction_by_scenario[scenario_name]
        if friction is None:
            geometry_by_scenario[scenario_name] = elevated_geometry if scenario["uses_elevated"] else base_geometry
            continue
        geom_path = case_dir / "generated" / f"geo_{exp_tag}{scenario['code']}.slf"
        write_geometry_from_rows(
            rows=geom_rows,
            triangle_csv=triangle_csv,
            perimeter_csv=perimeter_csv,
            output_slf=geom_path,
            title=f"{exp_id.upper()} {scenario_name.upper()} GEOMETRY",
            friction_ids=read_zone_ids(friction[1], npoin=npoin),
        )
        geometry_by_scenario[scenario_name] = geom_path

    # Generate the steering files and manifest rows for the requested mode.
    manifest_rows: list[dict[str, Any]] = []
    job_index = 0
    if args.mode == "events24":
        for event in EVENTS_24H:
            source_cas, source_lqd = event_source(source_case_dir, event["run_id"])
            require(source_cas, f"source CAS {event['run_id']}")
            lqd_path = case_dir / f"{exp_tag}_{event['tag']}.lqd"
            first_level, duration = write_lqd_from_rows(
                rows=parse_lqd_rows(source_lqd),
                target=lqd_path,
                boundary_count=LIQUID_BOUNDARY_COUNT,
                comment=f"source_run_id: {event['run_id']}",
            )
            for scenario in SCENARIOS:
                manifest_rows.append(
                    build_case_row(
                        exp_id=exp_id,
                        exp_root=exp_root,
                        case_dir=case_dir,
                        source_cas=source_cas,
                        event_id=event["event_id"],
                        run_id=event["run_id"],
                        scenario=scenario,
                        tag=event["tag"],
                        lqd_path=lqd_path,
                        first_level=first_level,
                        duration_seconds=duration,
                        geometry=geometry_by_scenario[scenario["scenario"]],
                        boundary_cli=boundary_cli,
                        friction=friction_by_scenario[scenario["scenario"]],
                        job_index=job_index,
                    )
                )
                job_index += 1
    elif args.mode == "continuous72":
        noaa_csvs = [project_path(path) for path in args.noaa_csv] if args.noaa_csv else [
            PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240112_20240114T12_navd88.csv",
            PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240113_20240115_navd88.csv",
        ]
        series = load_noaa_series(noaa_csvs)
        lqd_path = case_dir / f"{exp_tag}_j13w72.lqd"
        first_level, duration = write_stage_lqd(
            series=series,
            start=parse_time("2024-01-12T00:00:00Z"),
            end=parse_time("2024-01-15T00:00:00Z"),
            target=lqd_path,
            boundary_count=LIQUID_BOUNDARY_COUNT,
        )
        source_cas = source_case_dir / "p2wet_d30_noaa_20240113c4_sp.cas"
        for scenario in SCENARIOS:
            manifest_rows.append(
                build_case_row(
                    exp_id=exp_id,
                    exp_root=exp_root,
                    case_dir=case_dir,
                    source_cas=source_cas,
                    event_id="jan13_2024_72h",
                    run_id="20240113c4w72",
                    scenario=scenario,
                    tag="j13w72",
                    lqd_path=lqd_path,
                    first_level=first_level,
                    duration_seconds=duration,
                    geometry=geometry_by_scenario[scenario["scenario"]],
                    boundary_cli=boundary_cli,
                    friction=friction_by_scenario[scenario["scenario"]],
                    job_index=job_index,
                    start_utc="2024-01-12T00:00:00Z",
                    end_utc="2024-01-15T00:00:00Z",
                )
            )
            job_index += 1
    elif args.mode == "staged72":
        noaa_csvs = [project_path(path) for path in args.noaa_csv] if args.noaa_csv else DEFAULT_NOAA_CSVS
        series = load_noaa_series(noaa_csvs)
        source_cas = source_case_dir / "p2wet_d30_noaa_20240113c4_sp.cas"
        lqd_by_stage: dict[str, tuple[Path, float, float]] = {}
        for stage in STAGES:
            lqd_path = case_dir / f"{exp_tag}_{stage['stage_id']}.lqd"
            first_level, duration = write_stage_lqd(
                series=series,
                start=parse_time(stage["start_utc"]),
                end=parse_time(stage["end_utc"]),
                target=lqd_path,
                boundary_count=LIQUID_BOUNDARY_COUNT,
            )
            lqd_by_stage[stage["stage_id"]] = (lqd_path, first_level, duration)
        for stage in STAGES:
            stage_id = stage["stage_id"]
            lqd_path, first_level, duration = lqd_by_stage[stage_id]
            for scenario in SCENARIOS:
                previous_slf = ""
                if stage_id == "b":
                    previous_slf = f"r2d_{exp_tag}{scenario['code']}_a.slf"
                elif stage_id == "c":
                    previous_slf = f"r2d_{exp_tag}{scenario['code']}_b.slf"
                manifest_rows.append(
                    build_case_row(
                        exp_id=exp_id,
                        exp_root=exp_root,
                        case_dir=case_dir,
                        source_cas=source_cas,
                        event_id=f"jan13_2024_{stage_id}",
                        run_id=f"20240113c4_{stage_id}",
                        scenario=scenario,
                        tag=stage_id,
                        lqd_path=lqd_path,
                        first_level=first_level,
                        duration_seconds=duration,
                        geometry=geometry_by_scenario[scenario["scenario"]],
                        boundary_cli=boundary_cli,
                        friction=friction_by_scenario[scenario["scenario"]],
                        job_index=job_index,
                        previous_slf=previous_slf,
                        start_utc=stage["start_utc"],
                        end_utc=stage["end_utc"],
                        extra={"stage_label": stage["stage_label"], "stage_offset_hours": stage["offset_hours"]},
                    )
                )
                job_index += 1
    elif args.mode == "future_slr":
        source_cas, source_lqd = event_source(source_case_dir, "20240113c4")
        base_rows = parse_lqd_rows(source_lqd)
        for year, slr_inches in SLR_INCHES.items():
            delta_m = slr_inches * 0.0254
            year_tag = f"y{year}"
            lqd_path = case_dir / f"{exp_tag}_{year_tag}.lqd"
            first_level, duration = write_lqd_from_rows(
                rows=base_rows,
                target=lqd_path,
                boundary_count=LIQUID_BOUNDARY_COUNT,
                delta_m=delta_m,
                comment=f"Jan. 13 event plus SLR {slr_inches:.3f} in for {year}",
            )
            for scenario in SCENARIOS:
                manifest_rows.append(
                    build_case_row(
                        exp_id=exp_id,
                        exp_root=exp_root,
                        case_dir=case_dir,
                        source_cas=source_cas,
                        event_id=f"jan13_2024_slr_{year}",
                        run_id=f"20240113c4_slr_{year}",
                        scenario=scenario,
                        tag=year_tag,
                        lqd_path=lqd_path,
                        first_level=first_level,
                        duration_seconds=duration,
                        geometry=geometry_by_scenario[scenario["scenario"]],
                        boundary_cli=boundary_cli,
                        friction=friction_by_scenario[scenario["scenario"]],
                        job_index=job_index,
                        extra={"scenario_year": year, "slr_inches": slr_inches, "slr_m": delta_m},
                    )
                )
                job_index += 1
    elif args.mode == "future_slr_continuous72":
        noaa_csvs = [project_path(path) for path in args.noaa_csv] if args.noaa_csv else [
            PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240112_20240114T12_navd88.csv",
            PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240113_20240115_navd88.csv",
        ]
        series = load_noaa_series(noaa_csvs)
        source_cas = source_case_dir / "p2wet_d30_noaa_20240113c4_sp.cas"
        start = parse_time("2024-01-12T00:00:00Z")
        end = parse_time("2024-01-15T00:00:00Z")
        for year, slr_inches in SLR_INCHES.items():
            delta_m = slr_inches * 0.0254
            year_tag = f"y{year}w72"
            lqd_path = case_dir / f"{exp_tag}_{year_tag}.lqd"
            first_level, duration = write_noaa_lqd_with_delta(
                series=series,
                start=start,
                end=end,
                target=lqd_path,
                boundary_count=LIQUID_BOUNDARY_COUNT,
                delta_m=delta_m,
                comment=f"Jan. 13 72h window plus SLR {slr_inches:.3f} in for {year}",
            )
            for scenario in SCENARIOS:
                manifest_rows.append(
                    build_case_row(
                        exp_id=exp_id,
                        exp_root=exp_root,
                        case_dir=case_dir,
                        source_cas=source_cas,
                        event_id=f"jan13_2024_72h_slr_{year}",
                        run_id=f"20240113c4w72_slr_{year}",
                        scenario=scenario,
                        tag=year_tag,
                        lqd_path=lqd_path,
                        first_level=first_level,
                        duration_seconds=duration,
                        geometry=geometry_by_scenario[scenario["scenario"]],
                        boundary_cli=boundary_cli,
                        friction=friction_by_scenario[scenario["scenario"]],
                        job_index=job_index,
                        start_utc="2024-01-12T00:00:00Z",
                        end_utc="2024-01-15T00:00:00Z",
                        extra={"scenario_year": year, "slr_inches": slr_inches, "slr_m": delta_m},
                    )
                )
                job_index += 1
    else:
        raise SystemExit(f"Unsupported mode: {args.mode}")

    write_manifest(exp_root / "manifest.csv", manifest_rows)
    summary = {
        "experiment": exp_id,
        "mode": args.mode,
        "source_case_dir": rel_to_project(source_case_dir),
        "case_dir": rel_to_project(case_dir),
        "base_geometry": rel_to_project(base_geometry),
        "elevated_geometry": rel_to_project(elevated_geometry),
        "geometry_by_scenario": {
            name: rel_to_project(path) for name, path in sorted(geometry_by_scenario.items())
        },
        "manning": manning_stats,
        "crest_elevation_ft_navd88": args.crest_elevation_ft,
        "crest_elevation_m_navd88": crest_m,
        "surge_gate_node_count": len(gate_ids),
        "wall_node_count": len(wall_ids),
        "porous_node_count": len(porous_ids),
        "elevated_node_count": int(elevated_mask.sum()),
        "porous_active_node_count": int(porous_mask.sum()),
        "scenarios": SCENARIOS,
        "jobs": len(manifest_rows),
    }
    summary_path = exp_root / "preprocessing" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    readme = exp_root / "README.md"
    readme.write_text(
        f"# {exp_id}: Node-ID r2m_d30 experiment\n\n"
        f"Mode: `{args.mode}`\n\n"
        "Scenarios: baseline, surge_gate, porous_bw, combined.\n\n"
        "Interventions are applied from explicit node-id files under `data/raw/roi/`.\n",
        encoding="utf-8",
    )
    print(f"prepared={exp_root}")
    print(f"manifest={exp_root / 'manifest.csv'}")
    print(f"jobs={len(manifest_rows)}")
    print(f"mode={args.mode}")
    print(f"manning_mode={args.manning_mode}")
    print(f"elevated_nodes={int(elevated_mask.sum())}")
    print(f"porous_nodes={int(porous_mask.sum())}")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments for the node-id builder."""
    parser = argparse.ArgumentParser(description="Build node-id r2m_d30 experiments.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("events24", "continuous72", "staged72", "future_slr", "future_slr_continuous72"),
        required=True,
    )
    parser.add_argument("--manning-mode", choices=("uniform", "spatial"), required=True)
    parser.add_argument("--source-case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--node-surge-gate", type=Path, default=DEFAULT_NODE_SURGE_GATE)
    parser.add_argument("--node-wall", type=Path, default=DEFAULT_NODE_WALL)
    parser.add_argument("--node-porous-bw", type=Path, default=DEFAULT_NODE_POROUS)
    parser.add_argument("--manning-raster", type=Path, default=DEFAULT_MANNING_RASTER)
    parser.add_argument("--noaa-csv", type=Path, action="append", default=[])
    parser.add_argument("--manning-fallback-n", type=float, default=BACKGROUND_N)
    parser.add_argument("--crest-elevation-ft", type=float, default=11.0)
    parser.add_argument("--manning-n-porous", type=float, default=POROUS_N)
    return parser.parse_args()


def main() -> None:
    """Entry point for the node-id experiment builder."""
    build_experiment(parse_args())


if __name__ == "__main__":
    main()
