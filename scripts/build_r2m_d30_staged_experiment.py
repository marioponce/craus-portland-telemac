#!/usr/bin/env python3
"""Build staged Jan. 13 r2m_d30 experiments.

The staged experiments reuse the numerically stable
``r2m_d30_jan13_2024_20240113c4`` base case, but split the forcing into
three restartable 24-hour chunks:

- ``a``: 24 h before the Jan. 13 storm window.
- ``b``: 24 h during the Jan. 13 event.
- ``c``: 24 h after the event.

Stage ``b`` starts from the result of ``a``; stage ``c`` starts from the
result of ``b``. This keeps each SLURM task short and makes it possible to
resume the chain cleanly.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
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
    DEFAULT_SOLUTION,
    LIQUID_BOUNDARY_COUNT,
    MESH_CRS,
    POROUS_N,
    SOURCE_RUN_ID,
    TIME_STEP_SECONDS,
    check_case_lines,
    copy_required_inputs,
    experiment_tag,
    keyword_name,
    load_solution_layer,
    mask_points_in_geometry,
    nodes_as_arrays,
    project_path,
    read_nodes,
    rel_to_case,
    rel_to_project,
    replace_friction_block,
    require,
    sample_manning_raster,
    set_keyword,
    write_affected_outputs,
    write_geometry_from_rows,
    write_nodes,
    write_spatial_friction,
    write_uniform_solution_friction,
)


DEFAULT_NOAA_CSVS = [
    PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240112_20240114T12_navd88.csv",
    PROJECT_ROOT / "data" / "processed" / "noaa" / "portland_8418150_20240113_20240115_navd88.csv",
]

STAGES = [
    {
        "stage_id": "a",
        "stage_label": "pre_24h",
        "start_utc": "2024-01-12T00:00:00Z",
        "end_utc": "2024-01-13T00:00:00Z",
        "offset_hours": 0,
    },
    {
        "stage_id": "b",
        "stage_label": "event_24h",
        "start_utc": "2024-01-13T00:00:00Z",
        "end_utc": "2024-01-14T00:00:00Z",
        "offset_hours": 24,
    },
    {
        "stage_id": "c",
        "stage_label": "post_24h",
        "start_utc": "2024-01-14T00:00:00Z",
        "end_utc": "2024-01-15T00:00:00Z",
        "offset_hours": 48,
    },
]

DROP_WITHOUT_PREVIOUS = {
    "PREVIOUS COMPUTATION FILE",
    "PREVIOUS COMPUTATION FILE FORMAT",
    "INITIAL TIME SET TO ZERO",
}


def parse_time(value: str) -> datetime:
    """Parse an ISO timestamp and normalize it to UTC."""
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_noaa_series(paths: list[Path]) -> list[tuple[datetime, float]]:
    """Load and merge NOAA samples from one or more CSV files."""
    samples: dict[datetime, float] = {}
    for path in paths:
        require(path, "NOAA CSV forcing")
        with path.open(newline="", encoding="utf-8") as src:
            reader = csv.DictReader(src)
            if "datetime_utc" not in reader.fieldnames or "model_water_level_m" not in reader.fieldnames:
                raise SystemExit(f"NOAA CSV lacks required columns: {path}")
            for row in reader:
                if not row.get("datetime_utc") or not row.get("model_water_level_m"):
                    continue
                dt = parse_time(row["datetime_utc"])
                level = float(row["model_water_level_m"])
                if np.isfinite(level):
                    samples.setdefault(dt, level)
    if not samples:
        raise SystemExit("No NOAA samples loaded.")
    return sorted(samples.items())


def write_stage_lqd(
    *,
    series: list[tuple[datetime, float]],
    start: datetime,
    end: datetime,
    target: Path,
    boundary_count: int,
) -> tuple[float, int]:
    """Write a stage-specific liquid-boundary file from a NOAA time series."""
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
        "# TELEMAC-2D liquid-boundary file generated for staged r2m_d30 run.",
        f"# stage_start_utc: {start.isoformat().replace('+00:00', 'Z')}",
        f"# stage_end_utc: {end.isoformat().replace('+00:00', 'Z')}",
        "        T       " + "       ".join(columns),
        "        s       " + "       ".join(["m"] * boundary_count),
    ]
    for dt, level in rows:
        sec = int(round((dt - start).total_seconds()))
        values = "       ".join([f"{level:.6f}"] * boundary_count)
        lines.append(f"{sec}       {values}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    final_seconds = int(round((rows[-1][0] - start).total_seconds()))
    return rows[0][1], final_seconds


def stage_case_lines(
    *,
    source_cas: Path,
    title: str,
    geometry: Path,
    boundary_cli: Path,
    lqd_file: Path,
    result_name: str,
    previous_result_name: str | None,
    nsteps: int,
    level: float,
    prescribed_elevations_text: str,
    case_dir: Path,
    friction: tuple[Path, Path, int] | None,
) -> list[str]:
    """Build the CAS content for one stage, scenario, and forcing window."""
    raw_lines = source_cas.read_text(encoding="utf-8").splitlines()
    lines: list[str] = []
    for line in raw_lines:
        key = keyword_name(line)
        if previous_result_name is None and key in DROP_WITHOUT_PREVIOUS:
            continue
        lines.append(line)

    lines = set_keyword(lines, "TITLE", f"'{title}'")
    lines = set_keyword(lines, "GEOMETRY FILE", f"'{rel_to_case(geometry, case_dir)}'")
    lines = set_keyword(lines, "BOUNDARY CONDITIONS FILE", f"'{rel_to_case(boundary_cli, case_dir)}'")
    lines = set_keyword(lines, "LIQUID BOUNDARIES FILE", f"'{rel_to_case(lqd_file, case_dir)}'")
    lines = set_keyword(lines, "RESULTS FILE", f"'{result_name}'")
    lines = set_keyword(lines, "NUMBER OF TIME STEPS", f"{nsteps}")
    lines = set_keyword(lines, "PRESCRIBED ELEVATIONS", prescribed_elevations_text)
    if previous_result_name is None:
        lines = set_keyword(lines, "INITIAL CONDITIONS", "'CONSTANT ELEVATION'")
        lines = set_keyword(lines, "INITIAL ELEVATION", f"{level:.6f}")
    else:
        lines = set_keyword(lines, "PREVIOUS COMPUTATION FILE", f"'{previous_result_name}'")
        lines = set_keyword(lines, "PREVIOUS COMPUTATION FILE FORMAT", "'SERAFIN'")
        lines = set_keyword(lines, "INITIAL TIME SET TO ZERO", "YES")
    if friction is not None:
        lines = replace_friction_block(
            lines,
            friction_table=friction[0],
            zones_file=friction[1],
            n_zones=friction[2],
            case_dir=case_dir,
        )
    return lines


def write_stage_case(
    *,
    source_cas: Path,
    target_cas: Path,
    title: str,
    geometry: Path,
    boundary_cli: Path,
    lqd_file: Path,
    result_name: str,
    previous_result_name: str | None,
    nsteps: int,
    level: float,
    prescribed_elevations_text: str,
    case_dir: Path,
    friction: tuple[Path, Path, int] | None,
) -> None:
    """Write a staged TELEMAC steering file and validate its line lengths."""
    lines = stage_case_lines(
        source_cas=source_cas,
        title=title,
        geometry=geometry,
        boundary_cli=boundary_cli,
        lqd_file=lqd_file,
        result_name=result_name,
        previous_result_name=previous_result_name,
        nsteps=nsteps,
        level=level,
        prescribed_elevations_text=prescribed_elevations_text,
        case_dir=case_dir,
        friction=friction,
    )
    target_cas.write_text("\n".join(lines) + "\n", encoding="utf-8")
    check_case_lines(target_cas)


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the staged-experiment manifest CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_readme(*, exp_root: Path, exp_id: str, manning_mode: str) -> None:
    """Write a small README that documents the generated staged bundle."""
    text = f"""# {exp_id}: Staged Jan. 13 r2m_d30 Protection Experiment

This experiment uses the stable `r2m_d30_jan13_2024_20240113c4` base
geometry and boundary setup from `telemac/cases/portland_2m_eastdeep_navd88`.

Only two scenarios are generated:

- `baseline`
- `solution`, using `data/raw/roi/solution_0.shp`

The solution layers are interpreted as:

- `surge_gate`: elevated closed storm gate.
- `wall`: small elevated leakage-control wall.
- `porous_bw`: Manning n = {POROUS_N:.3f}.

The run is split into restartable 24-hour stages:

- `a`: 2024-01-12 00:00 UTC to 2024-01-13 00:00 UTC.
- `b`: 2024-01-13 00:00 UTC to 2024-01-14 00:00 UTC, restarted from `a`.
- `c`: 2024-01-14 00:00 UTC to 2024-01-15 00:00 UTC, restarted from `b`.

Manning mode: `{manning_mode}`.

Run order:

1. Submit stage `a`.
2. After `a` completes for both scenarios, submit stage `b`.
3. After `b` completes for both scenarios, submit stage `c`.
"""
    (exp_root / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments for the staged builder."""
    parser = argparse.ArgumentParser(description="Build staged stable r2m_d30 experiment.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--source-case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--solution", type=Path, default=DEFAULT_SOLUTION)
    parser.add_argument("--manning-mode", choices=("uniform", "spatial"), required=True)
    parser.add_argument("--manning-raster", type=Path, default=DEFAULT_MANNING_RASTER)
    parser.add_argument("--noaa-csv", type=Path, action="append", default=[])
    parser.add_argument("--manning-fallback-n", type=float, default=BACKGROUND_N)
    parser.add_argument("--crest-elevation-ft", type=float, default=11.0)
    parser.add_argument("--gate-buffer-m", type=float, default=10.0)
    parser.add_argument("--wall-buffer-m", type=float, default=7.5)
    parser.add_argument("--porous-buffer-m", type=float, default=10.0)
    parser.add_argument("--manning-n-porous", type=float, default=POROUS_N)
    return parser.parse_args()


def main() -> None:
    """Build the staged experiment bundle and write its manifest."""
    args = parse_args()
    exp_id = args.exp_id
    exp_root = project_path(args.exp_root).resolve()
    source_case_dir = project_path(args.source_case_dir).resolve()
    case_dir = exp_root / "telemac_case"
    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "logs").mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    copy_required_inputs(source_case_dir, case_dir)

    source_event = source_case_dir / "p2wet_d30_noaa_20240113c4_sp.cas"
    for path, label in [
        (source_event, "stable event CAS"),
        (project_path(args.solution), "solution_0 shapefile"),
    ]:
        require(path, label)
    if args.manning_mode == "spatial":
        require(project_path(args.manning_raster), "Manning raster")

    noaa_csvs = [project_path(path) for path in args.noaa_csv] if args.noaa_csv else DEFAULT_NOAA_CSVS
    noaa_series = load_noaa_series(noaa_csvs)

    node_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_nodes.csv"
    triangle_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_triangles.csv"
    perimeter_csv = case_dir / "generated" / f"{BASE_NAME}_boundary_perimeter.csv"
    base_geometry = case_dir / "generated" / f"geo_{BASE_NAME}.slf"
    boundary_cli = case_dir / "generated" / f"geo_{BASE_NAME}_c4.cli"

    # Load the shared mesh tables once, then derive protection masks from them.
    rows = read_nodes(node_csv)
    xs, ys, zs = nodes_as_arrays(rows)
    gate_geom = load_solution_layer(project_path(args.solution), layer_name="surge_gate", buffer_m=args.gate_buffer_m)
    wall_geom = load_solution_layer(project_path(args.solution), layer_name="wall", buffer_m=args.wall_buffer_m)
    porous_geom = load_solution_layer(project_path(args.solution), layer_name="porous_bw", buffer_m=args.porous_buffer_m)
    gate_mask = mask_points_in_geometry(xs, ys, gate_geom)
    wall_mask = mask_points_in_geometry(xs, ys, wall_geom)
    elevated_mask = gate_mask | wall_mask
    porous_raw_mask = mask_points_in_geometry(xs, ys, porous_geom)
    porous_mask = porous_raw_mask & ~elevated_mask
    if not elevated_mask.any():
        print("WARNING: surge_gate/wall did not select any mesh nodes.", flush=True)
    if not porous_mask.any():
        print("WARNING: porous_bw did not select any mesh nodes.", flush=True)

    crest_m = args.crest_elevation_ft * 0.3048
    final_z = zs.copy()
    final_z[elevated_mask] = np.maximum(final_z[elevated_mask], crest_m)
    solution_rows = [dict(row, z_dem=float(z_value)) for row, z_value in zip(rows, final_z)]
    tag = experiment_tag(exp_id)
    solution_geometry = case_dir / "generated" / f"geo_{tag}s.slf"
    write_geometry_from_rows(
        rows=solution_rows,
        triangle_csv=triangle_csv,
        perimeter_csv=perimeter_csv,
        output_slf=solution_geometry,
        title=f"{exp_id.upper()} SOLUTION GEOMETRY",
    )
    write_nodes(case_dir / "generated" / f"{tag}s_nodes.csv", solution_rows)
    write_affected_outputs(
        exp_root=exp_root,
        rows=rows,
        final_z=final_z,
        gate_mask=gate_mask,
        wall_mask=wall_mask,
        porous_mask=porous_mask,
    )

    baseline_friction: tuple[Path, Path, int] | None = None
    solution_friction: tuple[Path, Path, int] | None = None
    manning_stats: dict[str, Any] = {"mode": args.manning_mode}
    # Build the friction maps from the raster when the user requests it.
    if args.manning_mode == "spatial":
        manning = sample_manning_raster(
            nodes=rows,
            raster_path=project_path(args.manning_raster),
            fallback_n=args.manning_fallback_n,
        )
        baseline_friction = write_spatial_friction(
            case_dir=case_dir,
            exp_id=exp_id,
            scenario="baseline",
            manning_values=manning,
            porous_mask=None,
            porous_n=args.manning_n_porous,
        )
        solution_friction = write_spatial_friction(
            case_dir=case_dir,
            exp_id=exp_id,
            scenario="solution",
            manning_values=manning,
            porous_mask=porous_mask,
            porous_n=args.manning_n_porous,
        )
        manning_stats.update(
            {
                "raster": rel_to_project(project_path(args.manning_raster)),
                "min": float(np.nanmin(manning)),
                "max": float(np.nanmax(manning)),
                "mean": float(np.nanmean(manning)),
                "baseline_zone_count": baseline_friction[2],
                "solution_zone_count": solution_friction[2],
            }
        )
    else:
        solution_friction = write_uniform_solution_friction(
            case_dir=case_dir,
            exp_id=exp_id,
            porous_mask=porous_mask,
            background_n=BACKGROUND_N,
            porous_n=args.manning_n_porous,
        )
        manning_stats.update({"background_n": BACKGROUND_N, "solution_porous_n": args.manning_n_porous})

    lqd_info: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        stage_id = stage["stage_id"]
        start = parse_time(stage["start_utc"])
        end = parse_time(stage["end_utc"])
        lqd_path = case_dir / f"{tag}_{stage_id}.lqd"
        level, final_seconds = write_stage_lqd(
            series=noaa_series,
            start=start,
            end=end,
            target=lqd_path,
            boundary_count=LIQUID_BOUNDARY_COUNT,
        )
        lqd_info[stage_id] = {
            "lqd_path": lqd_path,
            "first_level_m": level,
            "final_seconds": final_seconds,
            "nsteps": int(round(final_seconds / TIME_STEP_SECONDS)),
        }

    # Emit one spinup/event pair per scenario for each restartable stage.
    manifest_rows: list[dict[str, Any]] = []
    job_index = 0
    for stage in STAGES:
        stage_id = stage["stage_id"]
        stage_lqd = lqd_info[stage_id]["lqd_path"]
        level = float(lqd_info[stage_id]["first_level_m"])
        nsteps = int(lqd_info[stage_id]["nsteps"])
        prescribed_text = prescribed_elevations(level, LIQUID_BOUNDARY_COUNT)
        for scenario in ["baseline", "solution"]:
            short = "b" if scenario == "baseline" else "s"
            prefix = f"{tag}{short}"
            geometry = base_geometry if scenario == "baseline" else solution_geometry
            friction = baseline_friction if scenario == "baseline" else solution_friction
            stage_cas = f"{prefix}_{stage_id}.cas"
            stage_slf = f"r2d_{prefix}_{stage_id}.slf"
            previous_slf = ""
            if stage_id == "b":
                previous_slf = f"r2d_{prefix}_a.slf"
            elif stage_id == "c":
                previous_slf = f"r2d_{prefix}_b.slf"
            write_stage_case(
                source_cas=source_event,
                target_cas=case_dir / stage_cas,
                title=f"{exp_id} {scenario} stage {stage_id}",
                geometry=geometry,
                boundary_cli=boundary_cli,
                lqd_file=stage_lqd,
                result_name=stage_slf,
                previous_result_name=previous_slf or None,
                nsteps=nsteps,
                level=level,
                prescribed_elevations_text=prescribed_text,
                case_dir=case_dir,
                friction=friction,
            )
            archive_dir = exp_root / "runs" / f"{job_index:03d}_r2d30_jan13_{scenario}_{stage_id}"
            manifest_rows.append(
                {
                    "job_index": job_index,
                    "event_id": f"jan13_2024_{stage_id}",
                    "storm_event_id": "jan13_2024",
                    "stage_id": stage_id,
                    "stage_label": stage["stage_label"],
                    "stage_offset_hours": stage["offset_hours"],
                    "start_utc": stage["start_utc"],
                    "end_utc": stage["end_utc"],
                    "scenario": scenario,
                    "calibration_base": "r2m_d30_jan13_2024_20240113c4",
                    "source_run_id": SOURCE_RUN_ID,
                    "manning_mode": args.manning_mode,
                    "case_dir": rel_to_project(case_dir),
                    "case_subdir": rel_to_project(case_dir),
                    "stage_cas": stage_cas,
                    "stage_lqd": rel_to_project(stage_lqd),
                    "stage_duration_seconds": lqd_info[stage_id]["final_seconds"],
                    "stage_nsteps": nsteps,
                    "geometry": rel_to_project(geometry),
                    "boundary_cli": rel_to_project(boundary_cli),
                    "friction_table": rel_to_project(friction[0]) if friction else "",
                    "zones_file": rel_to_project(friction[1]) if friction else "",
                    "previous_slf": rel_to_project(case_dir / previous_slf) if previous_slf else "",
                    "stage_slf": rel_to_project(case_dir / stage_slf),
                    "event_slf": rel_to_project(case_dir / stage_slf),
                    "archive_dir": rel_to_project(archive_dir),
                }
            )
            job_index += 1

    write_manifest(exp_root / "manifest.csv", manifest_rows)
    summary = {
        "experiment": exp_id,
        "source_case_dir": rel_to_project(source_case_dir),
        "case_dir": rel_to_project(case_dir),
        "calibration_base": "r2m_d30_jan13_2024_20240113c4",
        "solution": rel_to_project(project_path(args.solution)),
        "noaa_csvs": [rel_to_project(path) for path in noaa_csvs],
        "crest_elevation_ft_navd88": args.crest_elevation_ft,
        "crest_elevation_m_navd88": crest_m,
        "gate_buffer_m": args.gate_buffer_m,
        "wall_buffer_m": args.wall_buffer_m,
        "porous_buffer_m": args.porous_buffer_m,
        "surge_gate_nodes": int(gate_mask.sum()),
        "wall_nodes": int(wall_mask.sum()),
        "porous_nodes": int(porous_mask.sum()),
        "elevated_nodes": int(elevated_mask.sum()),
        "manning": manning_stats,
        "stages": STAGES,
    }
    summary_path = exp_root / "preprocessing" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_readme(exp_root=exp_root, exp_id=exp_id, manning_mode=args.manning_mode)
    print(f"prepared={exp_root}")
    print(f"manifest={exp_root / 'manifest.csv'}")
    print(f"jobs={len(manifest_rows)}")
    print(f"manning_mode={args.manning_mode}")
    print(f"surge_gate_nodes={int(gate_mask.sum())}")
    print(f"wall_nodes={int(wall_mask.sum())}")
    print(f"porous_nodes={int(porous_mask.sum())}")


if __name__ == "__main__":
    main()
