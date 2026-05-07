# CRAUS Portland TELEMAC

Minimal reproducibility bundle for three TELEMAC-2D experiment sets:

- `jan_events_24h`
- `jan_events_72h`
- `future_projections`

The repository keeps only the inputs and scripts needed to rebuild the cases
and verify the model setup. It intentionally leaves out jobs, container files,
and generated results.

## Experiments

- `jan_events_24h`: two 24-hour January storm windows, one on 10 January 2024
  and one on 13 January 2024.
- `jan_events_72h`: one continuous 72-hour January window from
  12 January 2024 00:00 UTC to 15 January 2024 00:00 UTC.
- `future_projections`: January 2024 forcing combined with projected
  sea-level-rise offsets for 2026, 2030, 2050, 2080, and 2100.

Each bundle uses the same Portland east-deep mesh and the same protection
feature source data, but the forcing window and the case naming differ.

## Core Inputs

- Mesh:
  - Base case: `telemac/cases/portland_2m_eastdeep_navd88`
  - Geometry: `generated/geo_p2meast88.slf`
  - Boundary file: `generated/geo_p2meast88_c4.cli`
  - Mesh tables: `generated/p2meast88_mesh_nodes.csv`,
    `generated/p2meast88_mesh_triangles.csv`,
    `generated/p2meast88_boundary_perimeter.csv`
  - The mesh is a 2 m refined Portland east-deep setup in UTM zone 19N
    (`EPSG:32619`).
- DEM and bathymetry:
  - The 5 m merged DEM/bathymetry raster is `data/processed/dem/dem_bath__x5.tif`.
    It replaces the 1 m raster in this bundle to keep the package smaller.
  - Node elevations come from the mesh node tables and are written into the
    Serafin geometry.
  - Protection geometries raise the local topography where the gate or wall is
    active.
  - The same base bathymetry is reused for all experiments unless the
    protection geometry changes the bed.
- Forcing:
  - NOAA station `8418150` is the water-level source.
  - 24-hour events use the stable Jan. 10 and Jan. 13 NOAA event files from the
    `portland_8418150` gauge.
  - The 72-hour bundle uses the NOAA NAVD88 CSV windows from 12 January to
    15 January 2024.
  - Future projections reuse the Jan. 13 forcing and add fixed sea-level-rise
    offsets.
- Manning roughness:
  - Spatial Manning values are sampled from `data/raw/manning_n_portland.tif`.
  - The fallback Manning value is `0.03`.
  - Porous breakwater nodes use `n = 0.08`.
- Basic model settings:
  - TELEMAC-2D time step: `5 s`
  - Liquid boundaries: `2`
  - Sea-level-rise offsets: `2026 = 0.006 in`, `2030 = 0.101 in`,
    `2050 = 0.574 in`, `2080 = 1.285 in`, `2100 = 1.758 in`
- Protection sources:
  - `data/raw/roi/portland_flood_observations.shp` and
    `data/raw/roi/portland_flood_observations_footprints.shp` provide the
    observed flood evidence for calibration and verification.
  - `data/raw/roi/outflow.shp` defines the outflow target geometry.
  - `data/raw/roi/solution.shp` and `data/raw/roi/solution_0.shp` provide the
    gate, wall, and porous breakwater solution geometries used to identify
    affected nodes.
  - `data/raw/roi/wwtp.shp` and `data/raw/roi/wwtp_centroid.shp` identify the
    WWTP asset used in the January event bundles.
  - `data/raw/roi/node_id_*` files provide the explicit node lists for the
    January event bundles.

## Quick Start

1. Create the conda environment:
   `conda env create -f environment.telemac.yml`
2. Activate it:
   `conda activate craus-portland-telemac`
3. Prepare one bundle, for example:
   `bash scripts/jan_events_24h/00_prepare_jan_events_24h.sh`
4. Run TELEMAC from your local installation using one of the generated `.cas`
   files listed in the bundle `manifest.csv`.

The generated outputs will appear under `outputs/jan_events_24h`,
`outputs/jan_events_72h`, or `outputs/future_projections`.
