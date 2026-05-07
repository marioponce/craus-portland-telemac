#!/usr/bin/env python3
"""Build Jan. 13 r2m_d30 baseline-vs-solution TELEMAC experiments.

This builder intentionally returns to the numerically stable Jan. 13 base:
``r2m_d30_jan13_2024_20240113c4`` in
``telemac/cases/portland_2m_eastdeep_navd88``.

Only two scenarios are prepared:

- ``baseline``: stable base geometry, no protection.
- ``solution``: complete ``solution_0.shp`` intervention:
  ``surge_gate`` and ``wall`` are raised as topographic closure nodes, while
  ``porous_bw`` is represented as a high-Manning dissipative line.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_portland_event_cases import (  # noqa: E402
    prescribed_elevations,
    read_lqd_summary,
    write_lqd_with_boundary_count,
    write_spinup_lqd,
)
from scripts.build_telemac_geometry_from_csv import (  # noqa: E402
    load_boundary_ipobo,
    load_triangles,
    write_serafin_geometry,
)


DEFAULT_CASE_DIR = PROJECT_ROOT / "telemac" / "cases" / "portland_2m_eastdeep_navd88"
DEFAULT_SOLUTION = PROJECT_ROOT / "data" / "raw" / "roi" / "solution_0.shp"
DEFAULT_MANNING_RASTER = PROJECT_ROOT / "data" / "raw" / "manning_n_portland.tif"
DEFAULT_LONG_JAN13_LQD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "noaa"
    / "portland_8418150_20240112_20240114T12_navd88.lqd"
)

BASE_NAME = "p2meast88"
EVENT_ID = "jan13_2024"
SOURCE_RUN_ID = "20240113c4"
SPINUP_SECONDS = 3600
TIME_STEP_SECONDS = 5.0
LIQUID_BOUNDARY_COUNT = 2
BACKGROUND_N = 0.030
POROUS_N = 0.080
MANNING_BIN = 0.001
MESH_CRS = "EPSG:32619"

EXPERIMENT_TAGS = {
    "jan_events_24h": "je24",
    "jan_events_72h": "je72",
    "future_projections": "fp",
}

FRICTION_KEYS = {
    "LAW OF BOTTOM FRICTION",
    "FRICTION COEFFICIENT",
    "FRICTION DATA",
    "FRICTION DATA FILE",
    "ZONES FILE",
    "MAXIMUM NUMBER OF FRICTION DOMAINS",
    "VEGETATION FRICTION",
}


def project_path(path: str | Path) -> Path:
    """Resolve a path relative to the repo root unless it is already absolute."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def experiment_tag(exp_id: str) -> str:
    """Return a compact file tag for an experiment identifier.

    The new descriptive experiment names are friendly for directory names, but
    TELEMAC steering files stay easier to scan when they keep a short tag.
    """
    return EXPERIMENT_TAGS.get(exp_id, exp_id)


def rel_to_project(path: Path) -> str:
    """Express a path relative to the repo root for portable manifests."""
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def rel_to_case(path: Path, case_dir: Path) -> str:
    """Express a path relative to the TELEMAC case directory."""
    return str(path.resolve().relative_to(case_dir.resolve()))


def require(path: Path, label: str) -> None:
    """Fail fast when a required input is missing."""
    if not path.exists():
        raise SystemExit(f"Missing {label}: {path}")


def keyword_name(line: str) -> str | None:
    """Extract the TELEMAC keyword name from a CAS line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("/"):
        return None
    match = re.match(r"^([^=:]+)\s*[=:]", stripped)
    if not match:
        return None
    return " ".join(match.group(1).upper().split())


def set_keyword(lines: list[str], key: str, value: str) -> list[str]:
    """Replace or append a TELEMAC keyword assignment."""
    key_norm = " ".join(key.upper().split())
    out: list[str] = []
    replaced = False
    for line in lines:
        if keyword_name(line) == key_norm:
            out.append(f"{key} = {value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key} = {value}")
    return out


def replace_friction_block(
    lines: list[str],
    *,
    friction_table: Path,
    zones_file: Path,
    n_zones: int,
    case_dir: Path,
) -> list[str]:
    """Swap the friction block in a CAS file with the generated one."""
    block = [
        "LAW OF BOTTOM FRICTION = 0",
        "FRICTION DATA = YES",
        f"FRICTION DATA FILE = '{rel_to_case(friction_table, case_dir)}'",
        f"ZONES FILE = '{rel_to_case(zones_file, case_dir)}'",
        f"MAXIMUM NUMBER OF FRICTION DOMAINS = {n_zones}",
        "VEGETATION FRICTION = NO",
    ]
    out: list[str] = []
    inserted = False
    for line in lines:
        if keyword_name(line) in FRICTION_KEYS:
            if not inserted:
                out.extend(block)
                inserted = True
            continue
        out.append(line)
    if not inserted:
        out.extend(block)
    return out


def check_case_lines(path: Path, *, max_chars: int = 72) -> None:
    """Reject generated CAS files with lines that are too long for DAMOCLES."""
    bad = [
        f"{path}:{lineno}: {len(line)} chars: {line}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if len(line) > max_chars
    ]
    if bad:
        raise SystemExit("Generated CAS has long DAMOCLES-sensitive lines:\n" + "\n".join(bad))


def read_nodes(path: Path) -> list[dict[str, float]]:
    """Read the prebuilt mesh node table into a stable node-id order."""
    rows: list[dict[str, float]] = []
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        for row in reader:
            rows.append(
                {
                    "node_id": int(row["node_id"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z_dem": float(row["z_dem"]),
                }
            )
    rows.sort(key=lambda row: int(row["node_id"]))
    return rows


def write_nodes(path: Path, rows: list[dict[str, float]]) -> None:
    """Write a mesh-node CSV with explicit node coordinates and bathymetry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=["node_id", "x", "y", "z_dem"])
        writer.writeheader()
        writer.writerows(rows)


def nodes_as_arrays(rows: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert node dictionaries into coordinate and elevation arrays."""
    xs = np.asarray([row["x"] for row in rows], dtype=float)
    ys = np.asarray([row["y"] for row in rows], dtype=float)
    zs = np.asarray([row["z_dem"] for row in rows], dtype=float)
    return xs, ys, zs


def union_geometry(gdf: Any) -> Any:
    """Return a single merged geometry from a GeoDataFrame."""
    if hasattr(gdf.geometry, "union_all"):
        return gdf.geometry.union_all()
    return gdf.geometry.unary_union


def load_solution_layer(path: Path, *, layer_name: str, buffer_m: float) -> Any:
    """Load and buffer one named protection layer from the solution shapefile."""
    import geopandas as gpd

    gdf = gpd.read_file(path)
    if gdf.empty:
        raise SystemExit(f"No solution features found in {path}")
    if gdf.crs is None:
        raise SystemExit(f"Solution layer is missing CRS: {path}")
    if "layer" not in gdf.columns:
        raise SystemExit(f"Solution layer must contain field 'layer': {path}")
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    gdf = gdf[gdf["layer"].astype(str).str.strip() == layer_name].copy()
    if gdf.empty:
        raise SystemExit(f"{path.name} has no layer={layer_name}")
    geom = union_geometry(gdf.to_crs(MESH_CRS))
    if geom.geom_type in {"LineString", "MultiLineString"}:
        return geom.buffer(buffer_m)
    return geom


def mask_points_in_geometry(xs: np.ndarray, ys: np.ndarray, geom: Any) -> np.ndarray:
    """Mark mesh nodes that fall inside a protection geometry."""
    from shapely.geometry import Point
    from shapely.prepared import prep

    mask = np.zeros(xs.shape, dtype=bool)
    if geom is None or geom.is_empty:
        return mask
    minx, miny, maxx, maxy = geom.bounds
    bbox = np.flatnonzero((xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy))
    if bbox.size == 0:
        return mask
    prepared = prep(geom)
    inside = [idx for idx in bbox if prepared.covers(Point(float(xs[idx]), float(ys[idx])))]
    if inside:
        mask[np.asarray(inside, dtype=int)] = True
    return mask


def copy_required_inputs(source_case_dir: Path, case_dir: Path) -> None:
    """Copy the base mesh inputs required to rebuild a TELEMAC case."""
    generated = case_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    for name in [
        f"geo_{BASE_NAME}.slf",
        f"geo_{BASE_NAME}_c4.cli",
        f"{BASE_NAME}_mesh_nodes.csv",
        f"{BASE_NAME}_mesh_triangles.csv",
        f"{BASE_NAME}_boundary_perimeter.csv",
    ]:
        src = source_case_dir / "generated" / name
        require(src, f"source generated input {name}")
        shutil.copy2(src, generated / name)


def write_geometry_from_rows(
    *,
    rows: list[dict[str, float]],
    triangle_csv: Path,
    perimeter_csv: Path,
    output_slf: Path,
    title: str,
    friction_ids: np.ndarray | None = None,
) -> None:
    """Write a Serafin geometry from the mesh node and triangle CSV tables."""
    xs, ys, bottom = nodes_as_arrays(rows)
    ikle3 = load_triangles(triangle_csv)
    ipobo, _nptfr = load_boundary_ipobo(perimeter_csv, len(xs))
    if output_slf.exists():
        output_slf.unlink()
    output_slf.parent.mkdir(parents=True, exist_ok=True)
    write_serafin_geometry(
        output_slf,
        title,
        xs.astype(np.float32),
        ys.astype(np.float32),
        ikle3,
        ipobo,
        bottom.astype(np.float32),
        extra_vars=[("FRICTION ID", "", friction_ids.astype(np.float32))] if friction_ids is not None else None,
    )


def sample_manning_raster(
    *,
    nodes: list[dict[str, float]],
    raster_path: Path,
    fallback_n: float,
) -> np.ndarray:
    """Sample the Manning raster at each mesh node."""
    import rasterio
    from pyproj import CRS, Transformer

    coords = [(row["x"], row["y"]) for row in nodes]
    values = np.full(len(nodes), fallback_n, dtype=float)
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise SystemExit(f"Manning raster is missing CRS: {raster_path}")
        source_crs = CRS.from_user_input(MESH_CRS)
        target_crs = CRS.from_user_input(src.crs)
        sample_coords = coords
        if source_crs != target_crs:
            transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
            sample_coords = [transformer.transform(x, y) for x, y in coords]
        for idx, sample in enumerate(src.sample(sample_coords, masked=True)):
            value = sample[0]
            if np.ma.is_masked(value):
                continue
            value = float(value)
            if np.isfinite(value) and value > 0.0:
                values[idx] = value
    return values


def write_uniform_solution_friction(
    *,
    case_dir: Path,
    exp_id: str,
    porous_mask: np.ndarray,
    background_n: float,
    porous_n: float,
) -> tuple[Path, Path, int]:
    """Write a two-zone friction setup with a porous breakwater override."""
    tag = experiment_tag(exp_id)
    out_dir = case_dir / "generated" / "fr"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_file = out_dir / f"{tag}s.bfr"
    friction_table = out_dir / f"{tag}s.tbl"
    with zones_file.open("w", encoding="utf-8") as dst:
        for node_number, is_porous in enumerate(porous_mask, start=1):
            dst.write(f"{node_number} {900 if bool(is_porous) else 100}\n")
    lines = [
        "* Uniform background plus porous_bw Manning override.",
        "* no      typeB  rB       typeV",
        f"{100:<8d} MANN   {background_n:.6f} NULL",
        f"{900:<8d} MANN   {porous_n:.6f} NULL",
        "END",
    ]
    friction_table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return friction_table, zones_file, 2


def write_spatial_friction(
    *,
    case_dir: Path,
    exp_id: str,
    scenario: str,
    manning_values: np.ndarray,
    porous_mask: np.ndarray | None,
    porous_n: float,
) -> tuple[Path, Path, int]:
    """Write a spatial Manning table with an optional porous override zone."""
    tag = experiment_tag(exp_id)
    scenario_tag = "b" if scenario == "baseline" else "s"
    out_dir = case_dir / "generated" / "fr"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_file = out_dir / f"{tag}{scenario_tag}.bfr"
    friction_table = out_dir / f"{tag}{scenario_tag}.tbl"

    rounded = np.round(manning_values / MANNING_BIN) * MANNING_BIN
    rounded = np.where(np.isfinite(rounded) & (rounded > 0.0), rounded, BACKGROUND_N)
    unique_n = sorted(float(value) for value in np.unique(rounded))
    zone_for_n = {value: 1000 + idx for idx, value in enumerate(unique_n)}
    node_zones = np.asarray([zone_for_n[float(value)] for value in rounded], dtype=int)

    include_porous = porous_mask is not None and bool(porous_mask.any())
    if include_porous:
        node_zones[porous_mask] = 900

    with zones_file.open("w", encoding="utf-8") as dst:
        for node_number, zone_id in enumerate(node_zones, start=1):
            dst.write(f"{node_number} {int(zone_id)}\n")

    lines = [
        "* Spatial Manning sampled from data/raw/manning_n_portland.tif.",
        "* no      typeB  rB       typeV",
    ]
    if include_porous:
        lines.append(f"{900:<8d} MANN   {porous_n:.6f} NULL")
    for value in unique_n:
        lines.append(f"{zone_for_n[value]:<8d} MANN   {value:.6f} NULL")
    lines.append("END")
    friction_table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return friction_table, zones_file, len(set(node_zones.tolist()))


def write_affected_outputs(
    *,
    exp_root: Path,
    rows: list[dict[str, float]],
    final_z: np.ndarray,
    gate_mask: np.ndarray,
    wall_mask: np.ndarray,
    porous_mask: np.ndarray,
) -> None:
    """Export the node subset touched by the protection geometry."""
    import geopandas as gpd
    from shapely.geometry import Point

    out_dir = exp_root / "preprocessing" / "solution"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "affected_nodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst)
        writer.writerow(["node_id", "x", "y", "z_original", "z_final", "surge_gate", "wall", "porous_bw"])
        for row, zf, gate, wall, porous in zip(rows, final_z, gate_mask, wall_mask, porous_mask):
            if bool(gate) or bool(wall) or bool(porous):
                writer.writerow(
                    [
                        int(row["node_id"]),
                        f"{row['x']:.3f}",
                        f"{row['y']:.3f}",
                        f"{row['z_dem']:.6f}",
                        f"{float(zf):.6f}",
                        int(bool(gate)),
                        int(bool(wall)),
                        int(bool(porous)),
                    ]
                )

    records = []
    for row, zf, gate, wall, porous in zip(rows, final_z, gate_mask, wall_mask, porous_mask):
        if bool(gate) or bool(wall) or bool(porous):
            records.append(
                {
                    "node_id": int(row["node_id"]),
                    "z_orig": float(row["z_dem"]),
                    "z_final": float(zf),
                    "surge_gate": int(bool(gate)),
                    "wall": int(bool(wall)),
                    "porous_bw": int(bool(porous)),
                    "geometry": Point(float(row["x"]), float(row["y"])),
                }
            )
    if records:
        gpkg = out_dir / "affected_nodes.gpkg"
        if gpkg.exists():
            gpkg.unlink()
        gpd.GeoDataFrame(records, geometry="geometry", crs=MESH_CRS).to_file(
            gpkg,
            layer="affected_nodes",
            driver="GPKG",
        )


def build_case(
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
    """Write one TELEMAC steering file for a scenario and forcing window."""
    # Start from the stable source case and rewrite only the fields that vary.
    lines = source_cas.read_text(encoding="utf-8").splitlines()
    lines = set_keyword(lines, "TITLE", f"'{title}'")
    lines = set_keyword(lines, "GEOMETRY FILE", f"'{rel_to_case(geometry, case_dir)}'")
    lines = set_keyword(lines, "BOUNDARY CONDITIONS FILE", f"'{rel_to_case(boundary_cli, case_dir)}'")
    lines = set_keyword(lines, "LIQUID BOUNDARIES FILE", f"'{rel_to_case(lqd_file, case_dir)}'")
    lines = set_keyword(lines, "RESULTS FILE", f"'{result_name}'")
    lines = set_keyword(lines, "NUMBER OF TIME STEPS", f"{nsteps}")
    lines = set_keyword(lines, "PRESCRIBED ELEVATIONS", prescribed_elevations_text)
    if previous_result_name is None:
        lines = set_keyword(lines, "INITIAL ELEVATION", f"{level:.6f}")
    else:
        lines = set_keyword(lines, "PREVIOUS COMPUTATION FILE", f"'{previous_result_name}'")
    if friction is not None:
        lines = replace_friction_block(
            lines,
            friction_table=friction[0],
            zones_file=friction[1],
            n_zones=friction[2],
            case_dir=case_dir,
        )
    target_cas.write_text("\n".join(lines) + "\n", encoding="utf-8")
    check_case_lines(target_cas)


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the experiment manifest CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_readme(
    *,
    exp_root: Path,
    exp_id: str,
    manning_mode: str,
    forcing_mode: str,
) -> None:
    """Write a short bundle-specific README into the output directory."""
    readme = f"""# {exp_id}: Jan. 13 r2m_d30 Stable Protection Run

This experiment is rebuilt from the numerically stable Jan. 13 base:
`r2m_d30_jan13_2024_20240113c4`.

Scenarios:

- `baseline`: no protection.
- `solution`: complete `data/raw/roi/solution_0.shp` intervention.

Layer handling in `solution_0.shp`:

- `surge_gate`: raised closed storm gate.
- `wall`: raised short leakage-control wall.
- `porous_bw`: high local Manning n = {POROUS_N:.3f}.

Experiment settings:

- Source case: `telemac/cases/portland_2m_eastdeep_navd88`.
- Geometry: `geo_p2meast88.slf`.
- Boundary CLI: `geo_p2meast88_c4.cli`.
- Forcing mode: `{forcing_mode}`.
- Manning mode: `{manning_mode}`.

The original TELEMAC case is not modified. Generated inputs live under
`outputs/{exp_id}/telemac_case`.
"""
    (exp_root / "README.md").write_text(readme, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments for the experiment builder."""
    parser = argparse.ArgumentParser(description="Build stable r2m_d30 Jan13 experiment.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--source-case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--solution", type=Path, default=DEFAULT_SOLUTION)
    parser.add_argument("--manning-mode", choices=("uniform", "spatial"), required=True)
    parser.add_argument("--forcing-mode", choices=("noaa24", "long60"), required=True)
    parser.add_argument("--manning-raster", type=Path, default=DEFAULT_MANNING_RASTER)
    parser.add_argument("--long-event-lqd", type=Path, default=DEFAULT_LONG_JAN13_LQD)
    parser.add_argument("--manning-fallback-n", type=float, default=BACKGROUND_N)
    parser.add_argument("--crest-elevation-ft", type=float, default=11.0)
    parser.add_argument("--gate-buffer-m", type=float, default=10.0)
    parser.add_argument("--wall-buffer-m", type=float, default=7.5)
    parser.add_argument("--porous-buffer-m", type=float, default=10.0)
    parser.add_argument("--manning-n-porous", type=float, default=POROUS_N)
    return parser.parse_args()


def main() -> None:
    """Build the full experiment bundle under the requested output root."""
    args = parse_args()
    exp_id = args.exp_id
    exp_root = project_path(args.exp_root).resolve()
    source_case_dir = project_path(args.source_case_dir).resolve()
    case_dir = exp_root / "telemac_case"
    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "logs").mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    copy_required_inputs(source_case_dir, case_dir)

    source_spinup = source_case_dir / "p2wet_d30_sp_20240113c4.cas"
    source_event = source_case_dir / "p2wet_d30_noaa_20240113c4_sp.cas"
    source_event_lqd = (
        source_case_dir / "p2wet_d30_ev_20240113c4.lqd"
        if args.forcing_mode == "noaa24"
        else project_path(args.long_event_lqd)
    )
    for path, label in [
        (source_spinup, "stable spinup CAS"),
        (source_event, "stable event CAS"),
        (source_event_lqd, "event forcing LQD"),
        (project_path(args.solution), "solution_0 shapefile"),
    ]:
        require(path, label)
    if args.manning_mode == "spatial":
        require(project_path(args.manning_raster), "Manning raster")

    node_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_nodes.csv"
    triangle_csv = case_dir / "generated" / f"{BASE_NAME}_mesh_triangles.csv"
    perimeter_csv = case_dir / "generated" / f"{BASE_NAME}_boundary_perimeter.csv"
    base_geometry = case_dir / "generated" / f"geo_{BASE_NAME}.slf"
    boundary_cli = case_dir / "generated" / f"geo_{BASE_NAME}_c4.cli"

    # Load the base mesh tables before we change the bed or write new geometry.
    rows = read_nodes(node_csv)
    xs, ys, zs = nodes_as_arrays(rows)
    gate_geom = load_solution_layer(
        project_path(args.solution),
        layer_name="surge_gate",
        buffer_m=args.gate_buffer_m,
    )
    wall_geom = load_solution_layer(
        project_path(args.solution),
        layer_name="wall",
        buffer_m=args.wall_buffer_m,
    )
    porous_geom = load_solution_layer(
        project_path(args.solution),
        layer_name="porous_bw",
        buffer_m=args.porous_buffer_m,
    )
    # Build the protection masks from the solution shapefile layers.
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

    event_lqd = case_dir / f"{exp_id}_lb2_ev_j13.lqd"
    spinup_lqd = case_dir / f"{exp_id}_lb2_sp_j13.lqd"
    write_lqd_with_boundary_count(source_event_lqd, event_lqd, LIQUID_BOUNDARY_COUNT)
    lqd_summary = read_lqd_summary(event_lqd)
    level = lqd_summary.first_level_m
    event_nsteps = int(round(lqd_summary.final_seconds / TIME_STEP_SECONDS))
    spinup_nsteps = int(round(SPINUP_SECONDS / TIME_STEP_SECONDS))
    write_spinup_lqd(
        spinup_lqd,
        level=level,
        duration_seconds=SPINUP_SECONDS,
        boundary_count=LIQUID_BOUNDARY_COUNT,
    )
    prescribed_text = prescribed_elevations(level, LIQUID_BOUNDARY_COUNT)
    run_id = "j13" if args.forcing_mode == "noaa24" else "j13w60"

    baseline_friction: tuple[Path, Path, int] | None = None
    solution_friction: tuple[Path, Path, int] | None = None
    manning_stats: dict[str, Any] = {"mode": args.manning_mode}
    # Build the friction tables either from the raster or from a uniform fallback.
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

    # Write one TELEMAC steering file per scenario and record it in the manifest.
    manifest_rows: list[dict[str, Any]] = []
    for job_index, scenario in enumerate(["baseline", "solution"]):
        short = "b" if scenario == "baseline" else "s"
        prefix = f"{experiment_tag(exp_id)}{short}"
        geometry = base_geometry if scenario == "baseline" else solution_geometry
        friction = baseline_friction if scenario == "baseline" else solution_friction
        spinup_cas = f"{prefix}_sp_{run_id}.cas"
        event_cas = f"{prefix}_ev_{run_id}.cas"
        spinup_slf = f"r2d_{prefix}_sp_{run_id}.slf"
        event_slf = f"r2d_{prefix}_ev_{run_id}.slf"
        build_case(
            source_cas=source_spinup,
            target_cas=case_dir / spinup_cas,
            title=f"{exp_id} {scenario} spinup",
            geometry=geometry,
            boundary_cli=boundary_cli,
            lqd_file=spinup_lqd,
            result_name=spinup_slf,
            previous_result_name=None,
            nsteps=spinup_nsteps,
            level=level,
            prescribed_elevations_text=prescribed_text,
            case_dir=case_dir,
            friction=friction,
        )
        build_case(
            source_cas=source_event,
            target_cas=case_dir / event_cas,
            title=f"{exp_id} {scenario} event",
            geometry=geometry,
            boundary_cli=boundary_cli,
            lqd_file=event_lqd,
            result_name=event_slf,
            previous_result_name=spinup_slf,
            nsteps=event_nsteps,
            level=level,
            prescribed_elevations_text=prescribed_text,
            case_dir=case_dir,
            friction=friction,
        )
        archive_dir = exp_root / "runs" / f"{job_index:03d}_r2d30_jan13_{scenario}"
        manifest_rows.append(
            {
                "job_index": job_index,
                "event_id": EVENT_ID,
                "run_id": run_id,
                "source_run_id": SOURCE_RUN_ID,
                "scenario": scenario,
                "calibration_base": "r2m_d30_jan13_2024_20240113c4",
                "forcing_mode": args.forcing_mode,
                "manning_mode": args.manning_mode,
                "case_dir": rel_to_project(case_dir),
                "case_subdir": rel_to_project(case_dir),
                "spinup_cas": spinup_cas,
                "event_cas": event_cas,
                "spinup_lqd": rel_to_project(spinup_lqd),
                "event_lqd": rel_to_project(event_lqd),
                "event_duration_seconds": f"{lqd_summary.final_seconds:.0f}",
                "event_nsteps": event_nsteps,
                "geometry": rel_to_project(geometry),
                "boundary_cli": rel_to_project(boundary_cli),
                "friction_table": rel_to_project(friction[0]) if friction else "",
                "zones_file": rel_to_project(friction[1]) if friction else "",
                "spinup_slf": rel_to_project(case_dir / spinup_slf),
                "event_slf": rel_to_project(case_dir / event_slf),
                "archive_dir": rel_to_project(archive_dir),
            }
        )

    write_manifest(exp_root / "manifest.csv", manifest_rows)
    preprocessing_summary = {
        "experiment": exp_id,
        "source_case_dir": rel_to_project(source_case_dir),
        "case_dir": rel_to_project(case_dir),
        "calibration_base": "r2m_d30_jan13_2024_20240113c4",
        "solution": rel_to_project(project_path(args.solution)),
        "forcing_mode": args.forcing_mode,
        "source_event_lqd": rel_to_project(source_event_lqd),
        "event_duration_hours": lqd_summary.final_seconds / 3600.0,
        "event_nsteps": event_nsteps,
        "crest_elevation_ft_navd88": args.crest_elevation_ft,
        "crest_elevation_m_navd88": crest_m,
        "gate_buffer_m": args.gate_buffer_m,
        "wall_buffer_m": args.wall_buffer_m,
        "porous_buffer_m": args.porous_buffer_m,
        "surge_gate_nodes": int(gate_mask.sum()),
        "wall_nodes": int(wall_mask.sum()),
        "porous_nodes": int(porous_mask.sum()),
        "elevated_nodes": int(elevated_mask.sum()),
        "min_z_original_m": float(np.nanmin(zs)),
        "max_z_original_m": float(np.nanmax(zs)),
        "min_z_solution_m": float(np.nanmin(final_z)),
        "max_z_solution_m": float(np.nanmax(final_z)),
        "manning": manning_stats,
    }
    summary_path = exp_root / "preprocessing" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(preprocessing_summary, indent=2) + "\n", encoding="utf-8")
    write_readme(
        exp_root=exp_root,
        exp_id=exp_id,
        manning_mode=args.manning_mode,
        forcing_mode=args.forcing_mode,
    )
    print(f"prepared={exp_root}")
    print(f"manifest={exp_root / 'manifest.csv'}")
    print(f"jobs={len(manifest_rows)}")
    print(f"forcing_mode={args.forcing_mode}")
    print(f"manning_mode={args.manning_mode}")
    print(f"surge_gate_nodes={int(gate_mask.sum())}")
    print(f"wall_nodes={int(wall_mask.sum())}")
    print(f"porous_nodes={int(porous_mask.sum())}")


if __name__ == "__main__":
    main()
