#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2026/03/31 09:49
#
#

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import earthaccess
import pandas as pd
import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------
# Helpers
# ---------------------------------------------------
def normalize_tile(tile: str) -> str:
    tile = str(tile).strip().upper()
    if not tile:
        raise ValueError("Tile ID cannot be empty.")
    return tile if tile.startswith("T") else f"T{tile}"


def split_tile(tile: str) -> dict:
    """
    Split T14TNL -> zone=14, lat_band=T, grid1=N, grid2=L
    """
    m = re.match(r"^T(\d{2})([A-Z])([A-Z])([A-Z])$", tile)
    if not m:
        raise ValueError(f"Invalid HLS tile: {tile}")
    zone, lat_band, grid1, grid2 = m.groups()
    return {
        "zone": zone,
        "lat_band": lat_band,
        "grid1": grid1,
        "grid2": grid2,
    }


def filename_from_url(url: str) -> str:
    return Path(urlparse(url).path).name


def parse_filename(filename: str) -> dict:
    """
    Parse:
      HLS.L30.T14TNL.2025184T172110.v2.0.B04.tif

    Returns:
      granule_name = HLS.L30.T14TNL.2025184T172110.v2.0
      product = L30
      tile = T14TNL
      sensing_time_raw = 2025184T172110
      version_tag = v2.0
      suffix = B04
      ext = tif
    """
    pattern = re.compile(
        r"^(HLS\.(S30|L30)\.(T[0-9]{2}[A-Z]{3})\.(\d{7}T\d{6})\.(v\d+\.\d+))\.([^.]+)\.([^.]+)$"
    )
    m = pattern.match(filename)
    if not m:
        return {
            "granule_name": None,
            "product": None,
            "tile": None,
            "sensing_time_raw": None,
            "version_tag": None,
            "suffix": None,
            "ext": None,
        }

    granule_name, product, tile, sensing_time_raw, version_tag, suffix, ext = m.groups()
    return {
        "granule_name": granule_name,
        "product": product,
        "tile": tile,
        "sensing_time_raw": sensing_time_raw,
        "version_tag": version_tag,
        "suffix": suffix,
        "ext": ext,
    }


def sensing_time_to_year(sensing_time_raw: str) -> int:
    """
    2025184T172110 -> 2025
    """
    return int(str(sensing_time_raw)[:4])


def build_local_dir(
    granule_name: str,
    out_dir: str | Path,
    product: str,
    tile: str,
    sensing_time_raw: str,
) -> Path:
    """
    {out_dir}/{product}/{year}/{zone}/{lat_band}/{grid1}/{grid2}
    """
    out_dir = Path(out_dir)
    tile_parts = split_tile(tile)
    year = sensing_time_to_year(sensing_time_raw)

    return (
        out_dir
        / product
        / str(year)
        / tile_parts["zone"]
        / tile_parts["lat_band"]
        / tile_parts["grid1"]
        / tile_parts["grid2"]
        / granule_name
    )


# ---------------------------------------------------
# Earthaccess search
# ---------------------------------------------------
def search_granules(
    short_name: str,
    version: str,
    start_date: str,
    end_date: str,
    count: int | None = None,
    tiles: Iterable[str] | None = None,
) -> list:
    base_kwargs = {
        "short_name": short_name,
        "version": version,
        "temporal": (start_date, end_date),
    }
    if count is not None:
        base_kwargs["count"] = count
    if tiles:
        # Filter server-side by tile granule_name pattern instead of paginating the global catalog
        results = []
        for tile in sorted({normalize_tile(t) for t in tiles}):
            kwargs = {**base_kwargs, "granule_name": f"*.{tile}.*"}
            results.extend(earthaccess.search_data(**kwargs))
        return results
    return earthaccess.search_data(**base_kwargs)


def granule_matches_any_tile(granule, tiles_norm: set[str]) -> bool:
    """
    Match by filenames inside data_links().
    """
    try:
        urls = granule.data_links()
    except Exception:
        urls = []

    for url in urls:
        fname = filename_from_url(url).upper()
        for tile in tiles_norm:
            if tile in fname:
                return True

    return False


def filter_granules_by_tiles(granules: list, tiles: Iterable[str]) -> list:
    tiles_norm = {normalize_tile(t) for t in tiles}
    return [g for g in granules if granule_matches_any_tile(g, tiles_norm)]


# ---------------------------------------------------
# Build one row per HLS granule/folder
# ---------------------------------------------------
def build_granule_rows(
    granules: list,
    out_dir: str | Path,
) -> list[dict]:
    """
    One row per HLS granule, e.g.
      HLS.L30.T14TNL.2025184T172110.v2.0

    Each row contains:
      - granule_name
      - product
      - tile
      - sensing_time_raw
      - version_tag
      - download_urls (list)
      - folder_url (common parent URL)
      - local_dir
      - n_files
    """
    rows = []
    seen_granules = set()

    for granule in granules:
        try:
            urls = granule.data_links()
        except Exception:
            urls = []

        # keep only HLS files we can parse
        parsed_items = []
        for url in urls:
            fname = filename_from_url(url)
            parsed = parse_filename(fname)
            if parsed["granule_name"] is not None:
                parsed_items.append((url, fname, parsed))

        if not parsed_items:
            continue

        # group within this granule object by HLS granule_name
        groups = {}
        for url, fname, parsed in parsed_items:
            gname = parsed["granule_name"]
            groups.setdefault(gname, {"parsed": parsed, "urls": []})
            groups[gname]["urls"].append(url)

        for granule_name, info in groups.items():
            if granule_name in seen_granules:
                continue
            seen_granules.add(granule_name)

            parsed = info["parsed"]
            urls_sorted = sorted(set(info["urls"]))
            folder_url = str(Path(urlparse(urls_sorted[0]).path).parent).replace("\\", "/")
            local_dir = build_local_dir(
                granule_name=granule_name,
                out_dir=out_dir,
                product=parsed["product"],
                tile=parsed["tile"],
                sensing_time_raw=parsed["sensing_time_raw"],
            )

            rows.append(
                {
                    "granule_name": granule_name,
                    "product": parsed["product"],
                    "tile": parsed["tile"],
                    "sensing_time_raw": parsed["sensing_time_raw"],
                    "version_tag": parsed["version_tag"],
                    "folder_url": folder_url,
                    "download_urls": urls_sorted,
                    "n_files": len(urls_sorted),
                    "local_dir": str(local_dir),
                }
            )

    return rows


# ---------------------------------------------------
# Download one HLS granule row at a time
# ---------------------------------------------------
def download_granule_table(
    df: pd.DataFrame,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Download using earthaccess-authenticated session.
    No username/password needed if already logged in.
    """

    logger.info("Creating authenticated session for downloads...")
    try:
        session = earthaccess.get_requests_https_session()
    except Exception:
        session = requests.Session()
    session.trust_env = True  # use environment variables for proxies, etc.

    df = df.copy()
    statuses = []
    downloaded_files_col = []

    cnt = len(df)
    for idx, row in df.iterrows():
        local_dir = Path(row["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)

        row_downloaded = []
        row_status = "downloaded"

        granule_name = row["granule_name"]
        logger.info(f"Downloading {idx+1}/{cnt}: {granule_name} with {len(row['download_urls'])} files")

        try:
            for url in row["download_urls"]:
                filename = filename_from_url(url)
                out_path = local_dir / filename

                logger.debug(f"Downloading {idx+1}/{cnt}: {filename} -> {out_path}")

                if out_path.exists() and not overwrite:
                    logger.warning(f"Downloading {idx+1}/{cnt}: File already exists, skipping: {out_path}")
                    row_downloaded.append(str(out_path))
                    continue

                tmp_path = out_path.with_suffix(out_path.suffix + ".part")
                with session.get(url, stream=True, timeout=180) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                tmp_path.replace(out_path)

                row_downloaded.append(str(out_path))

        except Exception as e:
            row_status = f"failed: {e}"

        statuses.append(row_status)
        downloaded_files_col.append(row_downloaded)

    df["download_status"] = statuses
    df["downloaded_files"] = downloaded_files_col

    logger.info(f"Download summary: {df['download_status'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------
# Main function
# ---------------------------------------------------
def query_download(
    tiles: Iterable[str],
    start_date: str,
    end_date: str,
    out_dir: str | Path,
    product: str = "both",
    version: str = "2.0",
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    count: int | None = None,
    overwrite: bool = False,
    download: bool = True,
    login_strategy: str = "netrc",
) -> tuple[pd.DataFrame, list]:
    """
    Query HLS with earthaccess, summarize as one row per HLS granule/folder,
    and optionally download all files for each row.

    Output folder:
      {out_dir}/{product}/{year}/{zone}/{lat_band}/{grid1}/{grid2}
    """
    product_norm = product.lower()
    if product_norm not in {"s30", "l30", "both"}:
        raise ValueError("product must be 'S30', 'L30', or 'both'.")

    logger.info("earthaccess.login...")
    if login_strategy == "environment":
        if not earthdata_username or not earthdata_password:
            raise ValueError(
                "earthdata_username and earthdata_password are required for login_strategy='environment'."
            )
        earthaccess.login(strategy="environment")
    elif login_strategy == "interactive":
        earthaccess.login(strategy="interactive")
    else:
        earthaccess.login(persist=True)

    short_names = []
    if product_norm in {"s30", "both"}:
        short_names.append("HLSS30")
    if product_norm in {"l30", "both"}:
        short_names.append("HLSL30")

    logger.info("search_granules...")
    granules_all = []
    for short_name in short_names:
        granules_all.extend(
            search_granules(
                short_name=short_name,
                version=version,
                start_date=start_date,
                end_date=end_date,
                count=count,
                tiles=tiles,
            )
        )

    logger.info("filter_granules_by_tiles...")
    granules_filtered = filter_granules_by_tiles(granules_all, tiles)
    rows = build_granule_rows(granules_filtered, out_dir=out_dir)
    df = pd.DataFrame(rows)

    if df.empty:
        df = pd.DataFrame(
            columns=[
                "granule_name",
                "product",
                "tile",
                "sensing_time_raw",
                "version_tag",
                "folder_url",
                "download_urls",
                "n_files",
                "local_dir",
            ]
        )
        return df, granules_filtered

    logger.info("summarizing in df...")
    df = df.sort_values(
        by=["tile", "sensing_time_raw", "product", "granule_name"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    logger.info(f"Found {len(df)} granules matching criteria.")

    if download:
        logger.info("download_granule_table...")
        df = download_granule_table(df=df, overwrite=overwrite)

    return df, granules_filtered
