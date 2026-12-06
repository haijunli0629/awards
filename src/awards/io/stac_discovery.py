from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

HLS_GRANULE_RE = re.compile(
    r"^HLS\.(?P<sensor>L30|S30)\.T(?P<tile>(?:0[1-9]|[1-5]\d|60)[C-HJ-NP-X][A-HJ-NP-Z]{2})\."
    r"(?P<year>\d{4})(?P<doy>\d{3})T(?P<hms>\d{6})\.v(?P<ver>\d+\.\d+)$"
)
S2_SAFE_RE = re.compile(
    r"^(?P<sensor>S2[A-Z])_MSIL2A_(?P<dt>\d{8}T\d{6})_(?P<baseline>N\d{4})_R(?P<orbit>\d{3})_"
    r"T(?P<tile>(?:0[1-9]|[1-5]\d|60)[C-HJ-NP-X][A-HJ-NP-Z]{2})_",
    re.IGNORECASE,
)
MGRS_TILE_RE = re.compile(r"^T?(?P<zone>0[1-9]|[1-5]\d|60)(?P<lat>[C-HJ-NP-X])(?P<sq>[A-HJ-NP-Z]{2})$")


@dataclass(frozen=True)
class SceneRecord:
    """Normalized satellite scene descriptor for local ingest."""

    scene_id: str
    sensor: str
    tile: str
    sensing_time: datetime
    assets: dict[str, str]
    cloud_cover: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    properties: dict[str, Any] = field(default_factory=dict)

    @property
    def year(self) -> int:
        return self.sensing_time.year

    @property
    def doy(self) -> int:
        return self.sensing_time.timetuple().tm_yday

    def sort_key(self) -> tuple[datetime, str, str, str]:
        return (self.sensing_time, self.sensor, self.tile, self.scene_id)


def normalize_mgrs_tile(tile: str) -> str:
    """Normalize ``'T14TNL'`` or ``'14tnl'`` to ``'14TNL'``."""
    raw = str(tile).strip().upper()
    m = MGRS_TILE_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid MGRS tile identifier: {tile!r}")
    return f"{m.group('zone')}{m.group('lat')}{m.group('sq')}"


def discover_local_hls(
    root_dir: str | Path,
    *,
    tiles: Iterable[str] | None = None,
    years: Iterable[int] | None = None,
    sensors: Iterable[str] = ("L30", "S30"),
) -> list[SceneRecord]:
    """Discover local HLS ``*.v2.0`` granule directories into ``SceneRecord`` objects."""
    root = Path(root_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"HLS root directory not found: {root}")

    tile_filter = {normalize_mgrs_tile(t) for t in tiles} if tiles is not None else None
    year_filter = {int(y) for y in years} if years is not None else None
    sensor_filter = {s.upper() for s in sensors}

    records: list[SceneRecord] = []
    for cur_root, dirnames, filenames in os.walk(root, followlinks=True):
        cur_path = Path(cur_root)
        m = HLS_GRANULE_RE.match(cur_path.name)
        if not m:
            dirnames.sort()
            continue

        # Matched a granule directory; no need to descend further.
        dirnames[:] = []
        sensor = m.group("sensor")
        tile = m.group("tile")
        year = int(m.group("year"))
        doy = int(m.group("doy"))
        hms = m.group("hms")

        if sensor not in sensor_filter:
            continue
        if tile_filter is not None and tile not in tile_filter:
            continue
        if year_filter is not None and year not in year_filter:
            continue

        try:
            sensing_time = datetime.strptime(f"{year}{doy:03d}T{hms}", "%Y%jT%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            logger.warning("Skipping HLS granule with invalid timestamp: %s", cur_path.name)
            continue
        if sensing_time.year != year:
            logger.warning("Skipping HLS granule with out-of-range DOY %03d for year %d: %s", doy, year, cur_path.name)
            continue
        prefix = f"{cur_path.name}."
        assets: dict[str, str] = {}
        for fname in sorted(filenames):
            low = fname.lower()
            if (low.endswith(".tif") or low.endswith(".tiff")) and fname.startswith(prefix):
                ext_len = 5 if low.endswith(".tiff") else 4
                band_key = fname[len(prefix) : -ext_len]
                assets[band_key] = str(cur_path / fname)

        if assets:
            records.append(
                SceneRecord(
                    scene_id=cur_path.name,
                    sensor=sensor,
                    tile=tile,
                    sensing_time=sensing_time,
                    assets=assets,
                    properties={"local_dir": str(cur_path)},
                )
            )

    records.sort(key=lambda r: r.sort_key())
    return records


def discover_local_s2(
    root_dir: str | Path,
    *,
    tiles: Iterable[str] | None = None,
    years: Iterable[int] | None = None,
) -> list[SceneRecord]:
    """Discover local Sentinel-2 L2A ``.SAFE`` directories into ``SceneRecord`` objects."""
    root = Path(root_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Sentinel-2 root directory not found: {root}")

    tile_filter = {normalize_mgrs_tile(t) for t in tiles} if tiles is not None else None
    year_filter = {int(y) for y in years} if years is not None else None

    records: list[SceneRecord] = []
    for cur_root, dirnames, _filenames in os.walk(root, followlinks=True):
        cur_path = Path(cur_root)
        if not cur_path.name.upper().endswith(".SAFE"):
            dirnames.sort()
            continue

        # Matched a .SAFE directory; prune traversal into its internal tree.
        dirnames[:] = []
        m = S2_SAFE_RE.match(cur_path.name)
        if not m:
            continue
        sensor = m.group("sensor").upper()
        tile = m.group("tile").upper()
        baseline = m.group("baseline").upper()
        try:
            sensing_time = datetime.strptime(m.group("dt"), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            logger.warning("Skipping Sentinel-2 .SAFE with invalid timestamp: %s", cur_path.name)
            continue

        if tile_filter is not None and tile not in tile_filter:
            continue
        if year_filter is not None and sensing_time.year not in year_filter:
            continue

        granule_root = cur_path / "GRANULE"
        if not granule_root.is_dir():
            continue
        granules = sorted(p for p in granule_root.iterdir() if p.is_dir())
        if not granules:
            continue

        mtd_msil2a = cur_path / "MTD_MSIL2A.xml"
        for g_idx, gdir in enumerate(granules):
            assets: dict[str, str] = {}
            mtd_tl = gdir / "MTD_TL.xml"
            if mtd_tl.is_file():
                assets["MTD_TL"] = str(mtd_tl)
            if mtd_msil2a.is_file():
                assets["MTD_MSIL2A"] = str(mtd_msil2a)

            img_count = 0
            for res in ("R10m", "R20m", "R60m"):
                rdir = gdir / "IMG_DATA" / res
                if not rdir.is_dir():
                    continue
                for img in sorted(rdir.iterdir()):
                    if not img.is_file() or img.suffix.lower() != ".jp2":
                        continue
                    if ".Harm." in img.name:
                        continue
                    parts = img.stem.split("_")
                    if len(parts) >= 3:
                        band_token = parts[-2]
                        if band_token not in assets:
                            assets[band_token] = str(img)
                            img_count += 1

            if img_count == 0:
                continue

            scene_id = cur_path.name if len(granules) == 1 else f"{cur_path.name}:{gdir.name}"
            records.append(
                SceneRecord(
                    scene_id=scene_id,
                    sensor=sensor,
                    tile=tile,
                    sensing_time=sensing_time,
                    assets=assets,
                    properties={
                        "local_dir": str(cur_path),
                        "granule_dir": str(gdir),
                        "granule_index": g_idx,
                        "baseline": baseline,
                    },
                )
            )

    records.sort(key=lambda r: r.sort_key())
    return records
