#!/usr/bin/env python
# coding: utf-8

import logging
import os
import sys
import time
from getpass import getpass
from pathlib import Path

import pandas as pd
import requests
from tqdm.auto import tqdm

from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)

PRODUCT_DICT = {
    1: "S2MSI1C",
    2: "S2MSI2A"
}

DOWNLOAD_BASE = "https://download.dataspace.copernicus.eu/odata/v1"
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1"

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CLIENT_ID = "cdse-public"

USERNAME = os.environ.get("CDSE_USERNAME") or input("CDSE username (email): ").strip()

if sys.platform == "win32":
    PWD = os.environ.get("CDSE_PASSWORD") or input("CDSE password (visible): ").strip()
else:
    PWD = os.environ.get("CDSE_PASSWORD") or getpass("CDSE password: ")

# If you use 2FA (TOTP), put it here; otherwise leave empty
# TOTP = os.environ.get("CDSE_TOTP") or input("TOTP (press Enter if none): ").strip()

DATA = {
    "client_id": CLIENT_ID,
    "username": USERNAME,
    "password": PWD,
    "grant_type": "password",
}
# if TOTP:
#     DATA["totp"] = TOTP

RESP = requests.post(TOKEN_URL, data=DATA, timeout=60)
RESP.raise_for_status()
ACCESS_TOKEN = RESP.json()["access_token"]
logger.info("Token OK (will expire; re-run this if downloads start failing).")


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

            file_util.rename(tmp, out_path)

    return out_path, "downloaded"


def download(start_date, end_date, tiles_list, cloud_cover, level, outdir, overwrite=False):
    logger.info("query...")
    df = query(tiles_list, start_date, end_date, level, cloud_cover)

    logger.info("download...")
    cnt = len(df)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        pid = row.Id
        name = row.Name

        tile = S2SafeDirUtil.parse_tile(name)
        tile_outdir = f"{outdir}/{tile}"
        file_util.mkdir(tile_outdir)

        out_path = f"{tile_outdir}/{safe_filename(name)}.zip"
        if not overwrite and file_util.exists(out_path):
            logger.warning(f"outfile exist: {out_path}")
            continue

        logger.info(f"{i}/{cnt}: {out_path}")
        try:
            path, status = download_one(pid, name, tile_outdir, ACCESS_TOKEN)
        except requests.HTTPError as e:
            msg = (pid, name, f"http_error:{getattr(e.response, 'status_code', None)}", "")
            logger.error(msg)
        except Exception as e:
            msg = (pid, name, f"error:{type(e).__name__}", "")
            logger.error(msg)

