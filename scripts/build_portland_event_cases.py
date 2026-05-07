#!/usr/bin/env python3

"""Create spinup and event TELEMAC steering files for Portland NOAA events."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_DIR = (
    PROJECT_ROOT / "telemac" / "cases" / "portland_5m_refined_wwtp_r300_eastcut_navd88"
)


@dataclass(frozen=True)
class LqdSummary:
    first_level_m: float
    final_seconds: float
    row_count: int
    boundary_count: int


def read_lqd_summary(path: Path) -> LqdSummary:
    """Summarize the time span and boundary width of an LQD file."""
    first_level: float | None = None
    final_seconds: float | None = None
    rows = 0
    boundary_count = 1
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("T "):
            boundary_count = max(1, sum(1 for part in line.split() if part.startswith("SL(")))
            continue
        if line.startswith("s"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            seconds = float(parts[0])
            level = float(parts[1])
        except ValueError:
            continue
        if first_level is None:
            first_level = level
        final_seconds = seconds
        rows += 1

    if first_level is None or final_seconds is None or rows < 2:
        raise SystemExit(f"Could not read at least two T/SL rows from {path}")
    return LqdSummary(
        first_level_m=first_level,
        final_seconds=final_seconds,
        row_count=rows,
        boundary_count=boundary_count,
    )


def relative_to_case_dir(path: Path, case_dir: Path) -> str:
    """Return a case-relative path when the target lives inside the case."""
    try:
        return str(path.resolve().relative_to(case_dir.resolve()))
    except ValueError:
        return str(path)


def lqd_header(boundary_count: int) -> list[str]:
    """Build the fixed TELEMAC header rows for an LQD file."""
    sl_columns = "       ".join(f"SL({idx})" for idx in range(1, boundary_count + 1))
    units = "       ".join("m" for _idx in range(boundary_count))
    return [f"        T       {sl_columns}", f"        s       {units}"]


def lqd_data_line(seconds: float, level: float, boundary_count: int) -> str:
    """Format one time/value row for a liquid-boundary file."""
    values = "       ".join(f"{level:.6f}" for _idx in range(boundary_count))
    return f"{seconds:.0f}       {values}"


def write_lqd_with_boundary_count(source: Path, target: Path, boundary_count: int) -> None:
    """Expand an existing LQD file so it has the requested boundary count."""
    if boundary_count < 1:
        raise SystemExit("--liquid-boundary-count must be at least 1")

    lines = [
        "# TELEMAC-2D liquid-boundary file expanded from a source LQD.",
        f"# source_lqd: {source}",
        f"# liquid_boundary_count: {boundary_count}",
        *lqd_header(boundary_count),
    ]
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("T ") or line.startswith("s"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            seconds = float(parts[0])
            level = float(parts[1])
        except ValueError:
            continue
        lines.append(lqd_data_line(seconds, level, boundary_count))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prescribed_elevations(level: float, boundary_count: int) -> str:
    """Return the TELEMAC prescribed-elevation string for all boundaries."""
    return " ; ".join(f"{level:.6f}" for _idx in range(boundary_count))


def write_spinup_lqd(path: Path, *, level: float, duration_seconds: int, boundary_count: int) -> None:
    """Write a constant-level spinup LQD covering the desired duration."""
    path.write_text(
        "\n".join(
            [
                "# TELEMAC-2D constant spinup liquid-boundary water level.",
                "# Datum: NAVD88.",
                f"# level_m: {level:.6f}",
                f"# liquid_boundary_count: {boundary_count}",
                *lqd_header(boundary_count),
                lqd_data_line(0.0, level, boundary_count),
                lqd_data_line(float(duration_seconds), level, boundary_count),
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def write_spinup_case(
    path: Path,
    *,
    base_name: str,
    run_id: str,
    boundary_cli_name: str,
    spinup_lqd_name: str,
    spinup_result_name: str,
    level: float,
    prescribed_elevations_text: str,
    time_step: float,
    nsteps: int,
    liquid_boundary_option: int | None,
    friction_coefficient: float,
) -> None:
    """Write the TELEMAC spinup steering file for a Portland event."""
    liquid_boundary_option_line = ""
    if liquid_boundary_option is not None:
        liquid_boundary_option_line = (
            f"OPTION FOR LIQUID BOUNDARIES = {liquid_boundary_option}\n"
        )

    path.write_text(
        f"""/---------------------------------------------------------------------/
/ {base_name} TELEMAC-2D {run_id} constant NAVD88 spinup.
/---------------------------------------------------------------------/
TITLE = '{base_name.upper()} {run_id} SPINUP'

GEOMETRY FILE = 'generated/geo_{base_name}.slf'
BOUNDARY CONDITIONS FILE = '{boundary_cli_name}'
LIQUID BOUNDARIES FILE = '{spinup_lqd_name}'
RESULTS FILE = '{spinup_result_name}'

TIME STEP = {time_step:.0f}.
NUMBER OF TIME STEPS = {nsteps}

VARIABLES FOR GRAPHIC PRINTOUTS = 'U,V,S,B,H'
GRAPHIC PRINTOUT PERIOD = 60
LISTING PRINTOUT PERIOD = 120

INITIAL CONDITIONS = 'CONSTANT ELEVATION'
INITIAL ELEVATION = {level:.6f}

LAW OF BOTTOM FRICTION = 4
FRICTION COEFFICIENT = {friction_coefficient:.6f}

PRESCRIBED ELEVATIONS = {prescribed_elevations_text}
{liquid_boundary_option_line}
MASS-BALANCE = YES
TREATMENT OF NEGATIVE DEPTHS = 1

/ Notes:
/ - Datum: NAVD88.
/ - Constant boundary equals the first NOAA event water level.
""",
        encoding="utf-8",
    )


def write_event_case(
    path: Path,
    *,
    base_name: str,
    run_id: str,
    boundary_cli_name: str,
    event_lqd_name: str,
    spinup_result_name: str,
    event_result_name: str,
    level: float,
    prescribed_elevations_text: str,
    time_step: float,
    nsteps: int,
    liquid_boundary_option: int | None,
    friction_coefficient: float,
) -> None:
    """Write the TELEMAC event steering file chained to the spinup result."""
    liquid_boundary_option_line = ""
    if liquid_boundary_option is not None:
        liquid_boundary_option_line = (
            f"OPTION FOR LIQUID BOUNDARIES = {liquid_boundary_option}\n"
        )

    path.write_text(
        f"""/---------------------------------------------------------------------/
/ {base_name} TELEMAC-2D NOAA {run_id} NAVD88 event from spinup.
/---------------------------------------------------------------------/
TITLE = '{base_name.upper()} NOAA {run_id} SPINUP'

GEOMETRY FILE = 'generated/geo_{base_name}.slf'
BOUNDARY CONDITIONS FILE = '{boundary_cli_name}'
PREVIOUS COMPUTATION FILE = '{spinup_result_name}'
PREVIOUS COMPUTATION FILE FORMAT = 'SERAFIN'
INITIAL TIME SET TO ZERO = YES
LIQUID BOUNDARIES FILE = '{event_lqd_name}'
RESULTS FILE = '{event_result_name}'

TIME STEP = {time_step:.0f}.
NUMBER OF TIME STEPS = {nsteps}

VARIABLES FOR GRAPHIC PRINTOUTS = 'U,V,S,B,H'
GRAPHIC PRINTOUT PERIOD = 60
LISTING PRINTOUT PERIOD = 120

LAW OF BOTTOM FRICTION = 4
FRICTION COEFFICIENT = {friction_coefficient:.6f}

PRESCRIBED ELEVATIONS = {prescribed_elevations_text}
{liquid_boundary_option_line}
MASS-BALANCE = YES
TREATMENT OF NEGATIVE DEPTHS = 1

/ Notes:
/ - Datum: NAVD88.
/ - Boundary file is NOAA Portland 8418150, MLLW converted to NAVD88.
""",
        encoding="utf-8",
    )


def check_damocles_line_lengths(paths: list[Path], *, max_chars: int = 72) -> None:
    """Fail fast if any generated steering file exceeds the DAMOCLES limit."""
    bad: list[str] = []
    for path in paths:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if len(line) > max_chars:
                bad.append(f"{path}:{lineno}: {len(line)} chars: {line}")
    if bad:
        raise SystemExit(
            "Generated steering file has lines longer than TELEMAC/DAMOCLES-safe limit:\n"
            + "\n".join(bad)
        )


def slug_from_event_id(event_id: str) -> str:
    """Build a short run identifier from the event name."""
    digits = "".join(ch for ch in event_id if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "", event_id)
    return cleaned[:16]


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments for the event-case builder."""
    parser = argparse.ArgumentParser(
        description="Build short-name TELEMAC spinup/event case files for a Portland NOAA event."
    )
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--base-name", default="p5mec88")
    parser.add_argument("--event-id", required=True, help="Event label, e.g. jan10_2024.")
    parser.add_argument("--run-id", help="Short run id for filenames, e.g. 20240110.")
    parser.add_argument("--event-lqd", type=Path, required=True)
    parser.add_argument(
        "--boundary-cli-name",
        default=None,
        help="Boundary CLI path as written in the CAS file.",
    )
    parser.add_argument("--time-step", type=float, default=5.0)
    parser.add_argument("--spinup-hours", type=float, default=1.0)
    parser.add_argument(
        "--liquid-boundary-count",
        type=int,
        default=1,
        help="Number of liquid boundaries to write in generated LQD/CAS files.",
    )
    parser.add_argument(
        "--liquid-boundary-option",
        type=int,
        choices=(1, 2),
        help="Set OPTION FOR LIQUID BOUNDARIES. Use 2 for Thompson.",
    )
    parser.add_argument(
        "--friction-coefficient",
        type=float,
        default=0.03,
        help="Bottom-friction coefficient written into the generated CAS files.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the spinup and event case files for one NOAA event."""
    args = parse_args()
    case_dir = args.case_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or slug_from_event_id(args.event_id)
    event_lqd = args.event_lqd
    if not event_lqd.is_absolute():
        event_lqd = (PROJECT_ROOT / event_lqd).resolve()
    source_summary = read_lqd_summary(event_lqd)
    boundary_count = max(args.liquid_boundary_count, source_summary.boundary_count)

    spinup_seconds = int(round(args.spinup_hours * 3600))
    spinup_nsteps = int(round(spinup_seconds / args.time_step))
    event_nsteps = int(round(source_summary.final_seconds / args.time_step))

    spinup_lqd = case_dir / f"{args.base_name}_sp_{run_id}.lqd"
    spinup_case = case_dir / f"{args.base_name}_sp_{run_id}.cas"
    event_case = case_dir / f"{args.base_name}_noaa24_{run_id}_sp.cas"
    generated_event_lqd = case_dir / f"{args.base_name}_noaa24_{run_id}.lqd"

    spinup_result_name = f"r2d_{args.base_name}_sp_{run_id}.slf"
    event_result_name = f"r2d_{args.base_name}_noaa24_{run_id}_sp.slf"
    boundary_cli_name = args.boundary_cli_name or f"generated/geo_{args.base_name}.cli"
    prescribed = prescribed_elevations(source_summary.first_level_m, boundary_count)

    write_lqd_with_boundary_count(event_lqd, generated_event_lqd, boundary_count)
    summary = read_lqd_summary(generated_event_lqd)

    write_spinup_lqd(
        spinup_lqd,
        level=summary.first_level_m,
        duration_seconds=spinup_seconds,
        boundary_count=boundary_count,
    )
    write_spinup_case(
        spinup_case,
        base_name=args.base_name,
        run_id=run_id,
        boundary_cli_name=boundary_cli_name,
        spinup_lqd_name=relative_to_case_dir(spinup_lqd, case_dir),
        spinup_result_name=spinup_result_name,
        level=summary.first_level_m,
        prescribed_elevations_text=prescribed,
        time_step=args.time_step,
        nsteps=spinup_nsteps,
        liquid_boundary_option=args.liquid_boundary_option,
        friction_coefficient=args.friction_coefficient,
    )
    write_event_case(
        event_case,
        base_name=args.base_name,
        run_id=run_id,
        boundary_cli_name=boundary_cli_name,
        event_lqd_name=relative_to_case_dir(generated_event_lqd, case_dir),
        spinup_result_name=spinup_result_name,
        event_result_name=event_result_name,
        level=summary.first_level_m,
        prescribed_elevations_text=prescribed,
        time_step=args.time_step,
        nsteps=event_nsteps,
        liquid_boundary_option=args.liquid_boundary_option,
        friction_coefficient=args.friction_coefficient,
    )
    check_damocles_line_lengths([spinup_case, event_case])

    print(f"event_id={args.event_id}")
    print(f"run_id={run_id}")
    print(f"lqd_rows={summary.row_count}")
    print(f"liquid_boundary_count={boundary_count}")
    print(f"first_level_m={summary.first_level_m:.6f}")
    print(f"event_seconds={summary.final_seconds:.0f}")
    print(f"spinup_case={spinup_case}")
    print(f"event_case={event_case}")
    print(f"boundary_cli_name={boundary_cli_name}")
    print(f"spinup_result={case_dir / spinup_result_name}")
    print(f"event_result={case_dir / event_result_name}")
    if args.liquid_boundary_option is not None:
        print(f"liquid_boundary_option={args.liquid_boundary_option}")
    print(f"friction_coefficient={args.friction_coefficient:.6f}")


if __name__ == "__main__":
    main()
