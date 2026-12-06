#!/usr/bin/env python
# coding: utf-8

import logging
import os
import re
import sys
import time
import zipfile
from getpass import getpass
from pathlib import Path

import pandas as pd
import requests
from tqdm.auto import tqdm

S2_TILE_RE = re.compile(r"_T(?P<tile>[0-9A-Za-z]{5})_")

logger = logging.getLogger(__name__)

PRODUCT_DICT = {
    1: "S2MSI1C",
    2: "S2MSI2A"
}

DOWNLOAD_BASE = "https://download.dataspace.copernicus.eu/odata/v1"
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1"

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CLIENT_ID = "cdse-public"

_CACHED_TOKEN = None
_TOKEN_EXPIRES_AT = 0.0
_CACHED_CREDENTIALS = None


def get_access_token(force_refresh: bool = False) -> str:
    """Lazily obtain and refresh the CDSE OAuth2 access token (never prompts at import time)."""
    global _CACHED_TOKEN, _TOKEN_EXPIRES_AT, _CACHED_CREDENTIALS
    now = time.time()
    if not force_refresh and _CACHED_TOKEN and now < (_TOKEN_EXPIRES_AT - 60):
        return _CACHED_TOKEN

    if _CACHED_CREDENTIALS is None:
        username = os.environ.get("CDSE_USERNAME") or input("CDSE username (email): ").strip()
        if sys.platform == "win32":
            pwd = os.environ.get("CDSE_PASSWORD") or input("CDSE password (visible): ").strip()
        else:
            pwd = os.environ.get("CDSE_PASSWORD") or getpass("CDSE password: ")
        _CACHED_CREDENTIALS = (username, pwd)

    username, pwd = _CACHED_CREDENTIALS
    data = {
        "client_id": CLIENT_ID,
        "username": username,
        "password": pwd,
        "grant_type": "password",
    }
    resp = requests.post(TOKEN_URL, data=data, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    _CACHED_TOKEN = payload["access_token"]
    expires_in = float(payload.get("expires_in", 600))
    _TOKEN_EXPIRES_AT = now + expires_in
    logger.info("CDSE token acquired (expires in %.0fs).", expires_in)
    return _CACHED_TOKEN


def build_filter(tiles, start, end, product_type, max_cloud=None):
    # Tile filtering: Sentinel-2 product Name contains "..._T32TQR_..." etc.
    tile_clause = " or ".join([f"contains(Name,'_T{t}_')" for t in tiles])
    tile_clause = f"({tile_clause})" if tile_clause else ""

    base = [
        "Collection/Name eq 'SENTINEL-2'",
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq '{product_type}')",
        f"ContentDate/Start gt {start}",
        f"ContentDate/Start lt {end}",
    ]
    if tile_clause:
        base.append(tile_clause)

    if max_cloud is not None:
        base.append(
            "Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and att/OData.CSC.DoubleAttribute/Value le "
            f"{float(max_cloud)})"
        )

    return " and ".join(base)


def query(tiles, start_date, end_date, product_type, max_cloud, outcsv=None):
    # ISO timestamps with Z (UTC), e.g. "2024-05-01T00:00:00.000Z"
    start = f"{start_date}T00:00:00.000Z"
    end = f"{end_date}T23:59:59.999Z"

    odata_filter = build_filter(tiles, start, end, PRODUCT_DICT[product_type], max_cloud)

    # Keep responses lighter: select only what we need
    select = "Id,Name,ContentLength,ContentDate,PublicationDate"
    orderby = "ContentDate/Start asc"
    top = 100  # page size

    query_url = (
        f"{CATALOGUE}/Products?"
        f"$filter={odata_filter}"
        f"&$select={select}"
        f"&$orderby={orderby}"
        f"&$top={top}"
    )

    sess = requests.Session()
    df = fetch_all_products(query_url, session=sess)
    cnt = len(df)
    logger.info(f"Found: {cnt} images")
    if cnt > 0 and 'Name' in df.columns:
        for i, name in enumerate(df['Name'].values, start=1):
            logger.info(f"{i}/{cnt}: {name}")

    if outcsv is not None:
        df.to_csv(outcsv, index=False, header=True, sep=',')
    return df


def fetch_all_products(url, session=None, sleep_s=1):
    session = session or requests.Session()
    rows = []

    while url:
        r = session.get(url, timeout=120)
        r.raise_for_status()
        js = r.json()
        rows.extend(js.get("value", []))
        url = js.get("@odata.nextLink")
        if url:
            time.sleep(sleep_s)

    return pd.DataFrame(rows)


def safe_filename(name: str) -> str:
    # Keep it filesystem-friendly
    name = name.replace("/", "_")
    return name


def download_one(product_id: str, name: str, out_dir: Path, token: str, chunk_size=1024*1024):
    url = f"{DOWNLOAD_BASE}/Products({product_id})/$value"
    headers = {"Authorization": f"Bearer {token}"}

    out_path = f"{out_dir}/{safe_filename(name)}.zip"

    with requests.Session() as s:
        s.headers.update(headers)
        with s.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", "0")) or None

            tmp = f"{out_path}.part"
            with open(tmp, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, unit_divisor=1024, leave=False, desc=name[:40]
            ) as pbar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    pbar.update(len(chunk))

            os.replace(tmp, out_path)

    return out_path, "downloaded"


def download(start_date, end_date, tiles_list, cloud_cover, level, outdir, overwrite=False, extract=True):
    logger.info("query...")
    df = query(tiles_list, start_date, end_date, level, cloud_cover)
    if df.empty:
        logger.warning("No Sentinel-2 products found to download.")
        return

    logger.info("download...")
    cnt = len(df)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        pid = row.Id
        name = row.Name

        match = S2_TILE_RE.search(name)
        if match is None:
            logger.error("Could not parse Sentinel-2 MGRS tile from %s", name)
            continue
        tile = match.group("tile")
        tile_outdir = str(Path(outdir) / tile)
        Path(tile_outdir).mkdir(parents=True, exist_ok=True)

        out_path = f"{tile_outdir}/{safe_filename(name)}.zip"
        safe_path = f"{tile_outdir}/{safe_filename(name)}"
        if not overwrite and (Path(out_path).exists() or (extract and Path(safe_path).exists())):
            logger.warning(f"outfile exist: {out_path}")
            continue

        logger.info(f"{i}/{cnt}: {out_path}")
        try:
            token = get_access_token()
            try:
                path, status = download_one(pid, name, tile_outdir, token)
            except requests.HTTPError as e:
                if getattr(e.response, "status_code", None) == 401:
                    logger.info("CDSE token expired; refreshing and retrying download...")
                    token = get_access_token(force_refresh=True)
                    path, status = download_one(pid, name, tile_outdir, token)
                else:
                    raise
            if extract and zipfile.is_zipfile(path):
                with zipfile.ZipFile(path, "r") as zf:
                    zf.extractall(tile_outdir)
        except requests.HTTPError as e:
            msg = (pid, name, f"http_error:{getattr(e.response, 'status_code', None)}", "")
            logger.error(msg)
        except Exception as e:
            msg = (pid, name, f"error:{type(e).__name__}", "")
            logger.error(msg)

