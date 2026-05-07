#!/usr/bin/env python3

"""Build a TELEMAC geometry SLF directly from mesh CSV tables.

This bypasses STBTEL/MED and writes a 2D SERAFIN geometry file with a valid
IPOBO boundary numbering derived from the known boundary perimeter.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from struct import pack, unpack

import numpy as np


def load_nodes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the node table and return x, y, and bottom arrays."""
    rows = []
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        for row in reader:
            rows.append(
                (
                    int(row["node_id"]),
                    float(row["x"]),
                    float(row["y"]),
                    float(row["z_dem"]),
                )
            )
    rows.sort(key=lambda item: item[0])
    xs = np.array([row[1] for row in rows], dtype=np.float32)
    ys = np.array([row[2] for row in rows], dtype=np.float32)
    bottom = np.array([row[3] for row in rows], dtype=np.float32)
    return xs, ys, bottom


def load_triangles(path: Path) -> np.ndarray:
    """Load the triangle connectivity table as a 1-based integer array."""
    rows = []
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        for row in reader:
            rows.append((int(row["n1"]), int(row["n2"]), int(row["n3"])))
    return np.array(rows, dtype=np.int32)


def load_boundary_ipobo(path: Path, npoin: int) -> tuple[np.ndarray, int]:
    """Build the IPOBO array from the ordered perimeter node table."""
    ipobo = np.zeros((npoin,), dtype=np.int32)
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        rows = list(reader)
    for order, row in enumerate(rows, start=1):
        node_id = int(row["node_id"])
        ipobo[node_id - 1] = order
    return ipobo, len(rows)


def detect_endian(fobj, expected_len: int = 80) -> str:
    """Detect the SELAFIN record endianness from the title record."""
    pos = fobj.tell()
    for endian in (">", "<"):
        fobj.seek(pos)
        length = unpack(endian + "i", fobj.read(4))[0]
        if length == expected_len:
            fobj.seek(pos)
            return endian
    raise ValueError("Could not detect SELAFIN endianness")


def read_raw_ipobo(path: Path) -> np.ndarray:
    """Read the raw IPOBO array back from an existing SELAFIN file."""
    with path.open("rb") as fobj:
        endian = detect_endian(fobj)
        fobj.read(4 + 80 + 4)
        _, nbv1, nbv2, _ = unpack(endian + "iiii", fobj.read(16))
        nvar = nbv1 + nbv2
        fobj.read((4 + 16 + 16 + 4) * nvar)
        dummy = unpack(endian + "12i", fobj.read(48))
        iparam = dummy[1:11]
        if iparam[9] == 1:
            fobj.read(32)
        _, nelem3, npoin3, ndp3, _nplan, _ = unpack(endian + "6i", fobj.read(24))
        fobj.read(4)
        fobj.read(4 * nelem3 * ndp3)
        fobj.read(4)
        fobj.read(4)
        ipobo = np.asarray(unpack(endian + str(npoin3) + "i", fobj.read(4 * npoin3)), dtype=np.int32)
        fobj.read(4)
    return ipobo


def write_serafin_geometry(
    output_slf: Path,
    title: str,
    xs: np.ndarray,
    ys: np.ndarray,
    ikle3: np.ndarray,
    ipobo: np.ndarray,
    bottom: np.ndarray,
    extra_vars: list[tuple[str, str, np.ndarray]] | None = None,
) -> None:
    """Write a compact 2D SERAFIN geometry file with optional extra fields."""
    endian = ">"
    ftype = "f"
    fsize = 4
    npoin = len(xs)
    nelem, ndp = ikle3.shape
    extra_vars = extra_vars or []
    title_bytes = title.encode("utf-8")
    if len(title_bytes) > 72:
        title_bytes = title_bytes[:72]
    title_record = title_bytes + b" " * (72 - len(title_bytes)) + b"SERAFIN "
    variables: list[tuple[bytes, bytes, np.ndarray]] = [
        ("BOTTOM".ljust(16).encode("utf-8"), "M".ljust(16).encode("utf-8"), bottom)
    ]
    for name, unit, values in extra_vars:
        if len(values) != npoin:
            raise ValueError(f"Variable {name} has {len(values)} values, expected {npoin}")
        variables.append((name[:16].ljust(16).encode("utf-8"), unit[:16].ljust(16).encode("utf-8"), values))
    iparam = [1, 0, 0, 0, 0, 0, 0, int(np.count_nonzero(ipobo)), 0, 1]
    datetime_values = [1972, 7, 13, 17, 24, 27]

    with output_slf.open("wb") as fobj:
        fobj.write(pack(endian + "i80si", 80, title_record, 80))
        fobj.write(pack(endian + "iiii", 8, len(variables), 0, 8))
        for varname, varunit, _values in variables:
            fobj.write(pack(endian + "i16s16si", 32, varname, varunit, 32))
        fobj.write(pack(endian + "i", 40))
        for value in iparam:
            fobj.write(pack(endian + "i", value))
        fobj.write(pack(endian + "i", 40))
        fobj.write(pack(endian + "i", 24))
        for value in datetime_values:
            fobj.write(pack(endian + "i", value))
        fobj.write(pack(endian + "i", 24))
        fobj.write(pack(endian + "6i", 16, nelem, npoin, ndp, 1, 16))
        fobj.write(pack(endian + "i", 4 * nelem * ndp))
        fobj.write(pack(endian + f"{nelem * ndp}I", *((ikle3.reshape(-1)).tolist())))
        fobj.write(pack(endian + "i", 4 * nelem * ndp))
        fobj.write(pack(endian + "i", 4 * npoin))
        fobj.write(pack(endian + f"{npoin}i", *(ipobo.tolist())))
        fobj.write(pack(endian + "i", 4 * npoin))
        fobj.write(pack(endian + "i", fsize * npoin))
        fobj.write(pack(endian + f"{npoin}{ftype}", *(xs.tolist())))
        fobj.write(pack(endian + "i", fsize * npoin))
        fobj.write(pack(endian + "i", fsize * npoin))
        fobj.write(pack(endian + f"{npoin}{ftype}", *(ys.tolist())))
        fobj.write(pack(endian + "i", fsize * npoin))
        fobj.write(pack(endian + "ifi", fsize, 0.0, fsize))
        for _varname, _varunit, values in variables:
            values = np.asarray(values, dtype=np.float32)
            fobj.write(pack(endian + "i", fsize * npoin))
            fobj.write(pack(endian + f"{npoin}{ftype}", *(values.tolist())))
            fobj.write(pack(endian + "i", fsize * npoin))


def main() -> None:
    """Run the command-line geometry conversion utility."""
    parser = argparse.ArgumentParser(description="Build TELEMAC geometry SLF directly from mesh CSV tables.")
    parser.add_argument("node_csv", help="CSV with node_id,x,y,z_dem")
    parser.add_argument("triangle_csv", help="CSV with elem_id,n1,n2,n3")
    parser.add_argument("perimeter_csv", help="CSV with order,node_id,side")
    parser.add_argument("output_slf", help="Output geometry SLF path")
    parser.add_argument("--title", default="PORTLAND_10 GEOMETRY", help="Title stored in the output SLF")
    args = parser.parse_args()

    node_csv = Path(args.node_csv).resolve()
    triangle_csv = Path(args.triangle_csv).resolve()
    perimeter_csv = Path(args.perimeter_csv).resolve()
    output_slf = Path(args.output_slf).resolve()
    output_slf.parent.mkdir(parents=True, exist_ok=True)

    xs, ys, bottom = load_nodes(node_csv)
    ikle3 = load_triangles(triangle_csv)
    ipobo, nptfr = load_boundary_ipobo(perimeter_csv, len(xs))

    if output_slf.exists():
        output_slf.unlink()

    write_serafin_geometry(output_slf, args.title, xs, ys, ikle3, ipobo, bottom)

    positive = ipobo[ipobo > 0]
    print(f"Wrote {output_slf}")
    print(f"npoin={len(xs)} nelem={len(ikle3)} nptfr={nptfr}")
    print(f"ipobo_positive_count={positive.size} ipobo_positive_unique={np.unique(positive).size if positive.size else 0}")
    raw_ipobo = read_raw_ipobo(output_slf)
    raw_positive = raw_ipobo[raw_ipobo > 0]
    print(
        "raw_ipobo_positive_count="
        f"{raw_positive.size} raw_ipobo_positive_unique={np.unique(raw_positive).size if raw_positive.size else 0}"
    )


if __name__ == "__main__":
    main()
