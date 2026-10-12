"""Minimal ASCII PLY reader used by the object-feature preprocessing step."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return XYZ coordinates and optional RGB values from an ASCII PLY file."""
    with path.open("r", encoding="utf-8") as handle:
        if handle.readline().strip() != "ply" or "ascii" not in handle.readline():
            raise ValueError(f"only ASCII PLY is supported: {path}")
        count, properties, in_vertex = None, [], False
        for line in handle:
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "end_header":
                break
            if fields[:2] == ["element", "vertex"]:
                count, in_vertex = int(fields[2]), True
            elif fields[0] == "element":
                in_vertex = False
            elif in_vertex and fields[0] == "property":
                properties.append(fields[-1])
        if count is None:
            raise ValueError(f"PLY vertex header missing: {path}")
        values = np.asarray(
            [line.split()[: len(properties)] for _, line in zip(range(count), handle)],
            dtype=np.float32,
        )
    names = {name: index for index, name in enumerate(properties)}
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"PLY lacks XYZ coordinates: {path}")
    xyz = values[:, [names["x"], names["y"], names["z"]]]
    rgb = (
        values[:, [names["red"], names["green"], names["blue"]]].astype(np.uint8)
        if {"red", "green", "blue"}.issubset(names)
        else None
    )
    return xyz, rgb
