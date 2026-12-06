from __future__ import annotations

import math
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pystac
import rasterio
from pystac import CatalogType
from rasterio.warp import transform_bounds, transform_geom

from awards.common.intervals import CompositeFrequency, RULE_DICT
from awards.io.cog_writer import is_metadata_layer

PROJ_EXT_URL = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
RASTER_EXT_URL = "https://stac-extensions.github.io/raster/v1.1.0/schema.json"
EO_EXT_URL = "https://stac-extensions.github.io/eo/v1.1.0/schema.json"
COG_MEDIA_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"

EO_BAND_CATALOG: dict[str, dict[str, Any]] = {
    "Aerosol": {"common_name": "coastal", "center_wavelength": 0.443},
    "Blue": {"common_name": "blue", "center_wavelength": 0.490},
    "Green": {"common_name": "green", "center_wavelength": 0.560},
    "Red": {"common_name": "red", "center_wavelength": 0.665},
    "RedEdge1": {"common_name": "rededge", "center_wavelength": 0.705},
    "RedEdge2": {"common_name": "rededge", "center_wavelength": 0.740},
    "RedEdge3": {"common_name": "rededge", "center_wavelength": 0.783},
    "Nir": {"common_name": "nir", "center_wavelength": 0.842},
    "Nnir": {"common_name": "nir08", "center_wavelength": 0.865},
    "Swir1": {"common_name": "swir16", "center_wavelength": 1.610},
    "Swir2": {"common_name": "swir22", "center_wavelength": 2.190},
    "Tir1": {"common_name": "lwir11", "center_wavelength": 10.90},
    "Tir2": {"common_name": "lwir12", "center_wavelength": 12.00},
    "B01": {"common_name": "coastal", "center_wavelength": 0.443},
    "B02": {"common_name": "blue", "center_wavelength": 0.490},
    "B03": {"common_name": "green", "center_wavelength": 0.560},
    "B04": {"common_name": "red", "center_wavelength": 0.665},
    "B05": {"common_name": "rededge", "center_wavelength": 0.705},
    "B06": {"common_name": "rededge", "center_wavelength": 0.740},
    "B07": {"common_name": "rededge", "center_wavelength": 0.783},
    "B08": {"common_name": "nir", "center_wavelength": 0.842},
    "B8A": {"common_name": "nir08", "center_wavelength": 0.865},
    "B11": {"common_name": "swir16", "center_wavelength": 1.610},
    "B12": {"common_name": "swir22", "center_wavelength": 2.190},
    "NDVI": {"description": "Normalized Difference Vegetation Index (scaled x10000)"},
    "EVI": {"description": "Enhanced Vegetation Index (scaled x10000)"},
    "SAVI": {"description": "Soil-Adjusted Vegetation Index (scaled x10000)"},
    "NIRv": {"description": "Near-Infrared Reflectance of Vegetation (scaled x10000)"},
    "NDWI": {"description": "Normalized Difference Water Index (scaled x10000)"},
    "NBR": {"description": "Normalized Burn Ratio (scaled x10000)"},
    "NDBI": {"description": "Normalized Difference Built-up Index (scaled x10000)"},
    "NDSI": {"description": "Normalized Difference Snow Index (scaled x10000)"},
    "NDTI": {"description": "Normalized Difference Tillage Index (scaled x10000)"},
    "SWSW": {"description": "Normalized SWIR1/SWIR2 Ratio (scaled x10000)"},
    "IRECI": {"description": "Inverted Red-Edge Chlorophyll Index (scaled x10000)"},
    "REP": {"description": "Red Edge Position wavelength in nm (unscaled)"},
}

SCALE_BY_BASE_BAND: dict[str, float] = {
    **{
        k: 0.0001
        for k in (
            "Aerosol", "Blue", "Green", "Red", "RedEdge1", "RedEdge2", "RedEdge3", "Nir", "Nnir", "Swir1", "Swir2",
            "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
            "NDVI", "EVI", "SAVI", "NIRv", "NDWI", "NBR", "NDBI", "NDSI", "NDTI", "SWSW", "IRECI",
        )
    },
    "Tir1": 0.01,
    "Tir2": 0.01,
    "REP": 1.0,
}

COMPOSITE_RULE_BY_NAME: dict[str, tuple[int, int]] = {
    freq.name: (rule.interval, rule.cnt) for freq, rule in RULE_DICT.items()
}


def format_iso_utc(dt: datetime) -> str:
    utc_dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return utc_dt.isoformat().replace("+00:00", "Z")


def parse_iso_utc(val: str | datetime) -> datetime:
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    s = str(val).strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def awards_interval(year: int, composite: str, period: int) -> tuple[datetime, datetime]:
    """Compute exact UTC ``(start_datetime, end_datetime)`` for a composite period."""
    year = int(year)
    period = int(period)
    days_in_year = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365

    if composite == CompositeFrequency.CF_1_Month.name:
        if not 1 <= period <= 12:
            raise ValueError(f"Invalid CF_1_Month period {period}; expected 1..12.")
        last_day = monthrange(year, period)[1]
        return (
            datetime(year, period, 1, 0, 0, 0, tzinfo=timezone.utc),
            datetime(year, period, last_day, 23, 59, 59, tzinfo=timezone.utc),
        )

    if composite not in COMPOSITE_RULE_BY_NAME:
        raise ValueError(f"Unsupported AWARDS composite frequency: {composite!r}")

    interval_days, cnt = COMPOSITE_RULE_BY_NAME[composite]
    max_period = days_in_year if composite == CompositeFrequency.CF_1_Day.name else cnt
    if not 1 <= period <= max_period:
        raise ValueError(f"Invalid {composite} period {period} for year {year}; expected 1..{max_period}.")

    start_doy = (period - 1) * interval_days + 1
    end_doy = days_in_year if period == max_period else min(period * interval_days, days_in_year)
    jan1 = datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    start_dt = jan1 + timedelta(days=start_doy - 1)
    end_dt = (jan1 + timedelta(days=end_doy - 1)).replace(hour=23, minute=59, second=59)
    return start_dt, end_dt


def awards_range_interval(start_year_nth: str, end_year_nth: str, composite: str) -> tuple[datetime, datetime]:
    """Compute UTC ``(start, end)`` for a multi-period range such as ``'2021.52'`` .. ``'2022.05'``."""
    sy, sp = (int(x) for x in start_year_nth.split("."))
    ey, ep = (int(x) for x in end_year_nth.split("."))
    start_dt, _ = awards_interval(sy, composite, sp)
    _, end_dt = awards_interval(ey, composite, ep)
    if end_dt < start_dt:
        raise ValueError(f"End interval {end_year_nth} precedes start interval {start_year_nth}.")
    return start_dt, end_dt


def stac_geometry_and_bbox(ds: rasterio.io.DatasetReader) -> tuple[dict[str, Any], list[float]]:
    if ds.crs is None:
        raise ValueError(f"Raster lacks CRS: {ds.name}")
    b = ds.bounds
    polygon = {
        "type": "Polygon",
        "coordinates": [
            [[b.left, b.bottom], [b.right, b.bottom], [b.right, b.top], [b.left, b.top], [b.left, b.bottom]]
        ],
    }
    geometry = transform_geom(ds.crs, "EPSG:4326", polygon, precision=7)
    bbox = [float(v) for v in transform_bounds(ds.crs, "EPSG:4326", *b, densify_pts=21)]
    return geometry, bbox


def raster_band_entry(ds: rasterio.io.DatasetReader, band_idx: int, band_name: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"data_type": str(ds.dtypes[band_idx - 1])}
    nd = ds.nodatavals[band_idx - 1] if ds.nodatavals else ds.nodata
    if nd is not None:
        nd_f = float(nd)
        if math.isnan(nd_f):
            entry["nodata"] = "nan"
        elif math.isinf(nd_f):
            entry["nodata"] = "inf" if nd_f > 0 else "-inf"
        else:
            entry["nodata"] = int(nd_f) if nd_f.is_integer() else nd_f

    px_x = math.hypot(float(ds.transform.a), float(ds.transform.b))
    px_y = math.hypot(float(ds.transform.d), float(ds.transform.e))
    if px_x > 0 and px_y > 0:
        if ds.crs is not None and ds.crs.is_geographic:
            # STAC Raster v1.1 requires spatial_resolution in meters.
            entry["spatial_resolution"] = round(px_y * 111320.0, 3)
        else:
            unit_factor = float(ds.crs.linear_units_factor[1]) if ds.crs is not None else 1.0
            entry["spatial_resolution"] = round(px_x * unit_factor, 3)

    base = band_name[5:] if band_name.startswith("NBAR_") else band_name
    if base in SCALE_BY_BASE_BAND:
        entry["scale"] = SCALE_BY_BASE_BAND[base]
    return entry


def build_stac_item(
    item_id: str,
    cog_assets: Mapping[str, str | Path],
    *,
    start_datetime: datetime,
    end_datetime: datetime,
    properties: Mapping[str, Any] | None = None,
    extra_assets: Mapping[str, tuple[str | Path, str, Sequence[str]]] | None = None,
) -> pystac.Item:
    """Create a STAC 1.0 Item referencing one or more multi-band or single-band COGs."""
    if not cog_assets:
        raise ValueError(f"cog_assets must be non-empty for STAC item {item_id!r}.")
    if parse_iso_utc(end_datetime) < parse_iso_utc(start_datetime):
        raise ValueError(
            f"end_datetime ({end_datetime}) must be >= start_datetime ({start_datetime}) for STAC item {item_id!r}."
        )

    item_props: dict[str, Any] = {
        "start_datetime": format_iso_utc(start_datetime),
        "end_datetime": format_iso_utc(end_datetime),
    }
    if properties:
        item_props.update(properties)

    geometry: dict[str, Any] | None = None
    bbox: list[float] | None = None
    built_assets: list[tuple[str, pystac.Asset]] = []

    for asset_key, cog_path_raw in cog_assets.items():
        cog_path = Path(cog_path_raw).resolve()
        with rasterio.open(cog_path) as ds:
            if ds.crs is None:
                raise ValueError(f"Missing CRS in COG: {cog_path}")
            if geometry is None:
                geometry, bbox = stac_geometry_and_bbox(ds)

            epsg = ds.crs.to_epsg()
            extra: dict[str, Any] = {
                "proj:shape": [int(ds.height), int(ds.width)],
                "proj:transform": list(ds.transform)[:6] + [0.0, 0.0, 1.0],
            }
            if epsg is not None:
                extra["proj:code"] = f"EPSG:{epsg}"
            else:
                extra["proj:wkt2"] = ds.crs.to_wkt(version="WKT2_2019")

            descs = tuple((d or f"band_{i}") for i, d in enumerate(ds.descriptions, start=1))
            extra["raster:bands"] = [raster_band_entry(ds, i, descs[i - 1]) for i in range(1, ds.count + 1)]
            eo_bands: list[dict[str, Any]] = []
            for b in descs:
                base = b[5:] if b.startswith("NBAR_") else b
                eo_entry: dict[str, Any] = {"name": b}
                if base in EO_BAND_CATALOG:
                    eo_entry.update(EO_BAND_CATALOG[base])
                eo_bands.append(eo_entry)
            extra["eo:bands"] = eo_bands

            roles = ["metadata"] if all(is_metadata_layer(b) for b in descs) else ["data"]
            built_assets.append(
                (
                    asset_key,
                    pystac.Asset(
                        href=cog_path.as_posix(),
                        media_type=COG_MEDIA_TYPE,
                        roles=roles,
                        title=asset_key,
                        extra_fields=extra,
                    ),
                )
            )

    item = pystac.Item(
        id=item_id,
        geometry=geometry,
        bbox=bbox,
        datetime=None,
        properties=item_props,
    )
    item.stac_extensions.extend([PROJ_EXT_URL, RASTER_EXT_URL, EO_EXT_URL])
    for asset_key, asset in built_assets:
        item.add_asset(asset_key, asset)

    if extra_assets:
        for asset_key, (target, media_type, roles) in extra_assets.items():
            item.add_asset(
                asset_key,
                pystac.Asset(
                    href=Path(target).resolve().as_posix(),
                    media_type=media_type,
                    roles=list(roles),
                    title=asset_key,
                ),
            )

    return item


def write_stac_catalog(
    catalog_dir: str | Path,
    items: Sequence[pystac.Item],
    *,
    catalog_id: str = "awards",
    collection_id: str = "awards-ard",
    title: str = "AWARDS Analysis Ready Data",
    description: str = "AWARDS multi-band ZSTD COG composites, metrics, and crop products.",
    license_id: str = "proprietary",
    merge_existing: bool = True,
) -> Path:
    """Write a self-contained static STAC 1.0 Catalog + Collection for ``items``."""
    out_dir = Path(catalog_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = out_dir / "catalog.json"

    merged_by_id: dict[str, pystac.Item] = {}
    preserved_collections: list[pystac.Collection] = []
    if merge_existing and catalog_path.is_file():
        existing_cat = pystac.Catalog.from_file(str(catalog_path))
        for child in existing_cat.get_children():
            if child.id == collection_id:
                for old_item in child.get_items():
                    old_item.make_asset_hrefs_absolute()
                    merged_by_id[old_item.id] = old_item.clone()
            elif isinstance(child, pystac.Collection):
                sib_items: list[pystac.Item] = []
                for old_item in child.get_items():
                    old_item.make_asset_hrefs_absolute()
                    sib_items.append(old_item.clone())
                sib_col = pystac.Collection(
                    id=child.id,
                    title=child.title,
                    description=child.description,
                    extent=child.extent.clone(),
                    license=child.license,
                )
                for sib_it in sib_items:
                    sib_col.add_item(sib_it)
                preserved_collections.append(sib_col)

    for new_item in items:
        item_copy = new_item.clone()
        item_copy.make_asset_hrefs_absolute()
        merged_by_id[item_copy.id] = item_copy

    all_items = list(merged_by_id.values())
    bboxes = [it.bbox for it in all_items if it.bbox is not None]
    starts: list[datetime] = []
    ends: list[datetime] = []
    for it in all_items:
        s_raw = it.properties.get("start_datetime") or it.datetime
        e_raw = it.properties.get("end_datetime") or it.datetime
        if s_raw is not None:
            starts.append(parse_iso_utc(s_raw))
        if e_raw is not None:
            ends.append(parse_iso_utc(e_raw))

    if bboxes:
        min_lat = min(b[1] for b in bboxes)
        max_lat = max(b[3] for b in bboxes)
        crossing = [b for b in bboxes if b[0] > b[2]]
        if not crossing:
            spatial_box = [min(b[0] for b in bboxes), min_lat, max(b[2] for b in bboxes), max_lat]
        elif len(crossing) == len(bboxes):
            spatial_box = [min(b[0] for b in crossing), min_lat, max(b[2] for b in crossing), max_lat]
        else:
            spatial_box = [-180.0, min_lat, 180.0, max_lat]
        spatial = pystac.SpatialExtent([spatial_box])
    else:
        spatial = pystac.SpatialExtent([[-180.0, -90.0, 180.0, 90.0]])

    temporal = pystac.TemporalExtent([[min(starts) if starts else None, max(ends) if ends else None]])

    collection = pystac.Collection(
        id=collection_id,
        title=title,
        description=description,
        extent=pystac.Extent(spatial=spatial, temporal=temporal),
        license=license_id,
    )
    catalog = pystac.Catalog(id=catalog_id, description=description)
    for sib_col in preserved_collections:
        catalog.add_child(sib_col)
    catalog.add_child(collection)

    for item in all_items:
        collection.add_item(item)

    catalog.normalize_hrefs(str(out_dir))
    catalog.make_all_asset_hrefs_relative()
    catalog.save(catalog_type=CatalogType.SELF_CONTAINED)
    return catalog_path
