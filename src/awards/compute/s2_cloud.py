from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from osgeo import gdal
from rasterio.transform import Affine

from awards.common import const
from awards.compute.device import as_device_tensor, resolve_device
from awards.compute.s2_preprocess import (
    S2AngleGrids5km,
    build_s2_mean_view_angles_5km,
    harmonize_s2_dn,
    interpolate_s2_angle_grid,
    needs_n0400_offset,
    resample_s2_band,
)
from awards.io.reader import RasterGrid, inspect_raster, read_raster_window
from awards.io.stac_discovery import SceneRecord

DEFAULT_SCL_CLOUD_LABELS: tuple[int, ...] = (1, 2, 3, 7, 8, 9, 10, 11)
FMASK_CLOUD_IDS: tuple[int, ...] = (2, 3, 4)
FMASK_LOCK = threading.Lock()


def map_category_to_cloud_mask(
    arr: torch.Tensor | np.ndarray,
    *,
    cloud_codes: Sequence[int],
    clear_codes: Sequence[int] | None,
    nodata_codes: Sequence[int],
    target_hw: tuple[int, int] | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Map categorical uint8 codes into canonical ``(0=clear, 1=cloud, 255=nodata)``."""
    for code in (*cloud_codes, *(clear_codes or ()), *nodata_codes):
        if not (0 <= int(code) <= 255):
            raise ValueError(f"Category code {code!r} outside valid uint8 range [0, 255].")

    t = as_device_tensor(arr, device=device)
    dev = t.device
    work = t.to(torch.int32) if t.dtype == torch.uint16 else t
    valid_range = (work >= 0) & (work <= 255)
    if work.is_floating_point():
        valid_range = valid_range & torch.isfinite(work)
    u8 = torch.where(valid_range, work, 255).to(torch.uint8)

    # Default unrecognised / out-of-range codes to 255 (NoData), never Clear.
    mask = torch.full(u8.shape, const.UInt8_NoData, dtype=torch.uint8, device=dev)
    if clear_codes is not None:
        is_clear = torch.zeros(u8.shape, dtype=torch.bool, device=dev)
        for c in clear_codes:
            is_clear = is_clear | (u8 == int(c))
        mask = torch.where(valid_range & is_clear, torch.tensor(0, dtype=torch.uint8, device=dev), mask)
    else:
        mask = torch.where(valid_range, torch.tensor(0, dtype=torch.uint8, device=dev), mask)

    is_cloud = torch.zeros(u8.shape, dtype=torch.bool, device=dev)
    for c in cloud_codes:
        is_cloud = is_cloud | (u8 == int(c))
    mask = torch.where(valid_range & is_cloud, torch.tensor(1, dtype=torch.uint8, device=dev), mask)

    is_nd = ~valid_range
    for c in nodata_codes:
        is_nd = is_nd | (u8 == int(c))
    mask = torch.where(is_nd, torch.tensor(const.UInt8_NoData, dtype=torch.uint8, device=dev), mask)

    if target_hw is not None and (mask.shape[-2], mask.shape[-1]) != (int(target_hw[0]), int(target_hw[1])):
        mask = resample_s2_band(mask, target_hw, mode="nearest")
    return mask


def scl_to_cloud_mask(
    scl: torch.Tensor | np.ndarray,
    *,
    cloud_labels: Sequence[int] = DEFAULT_SCL_CLOUD_LABELS,
    nodata_label: int = 0,
    target_hw: tuple[int, int] | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Convert an ESA SCL map (0..11) into canonical ``(0=clear, 1=cloud, 255=nodata)``."""
    return map_category_to_cloud_mask(
        scl,
        cloud_codes=cloud_labels,
        clear_codes=(4, 5, 6),
        nodata_codes=(nodata_label, 255),
        target_hw=target_hw,
        device=device,
    )


def fmask_cat_to_cloud_mask(
    fmask_cat: torch.Tensor | np.ndarray,
    *,
    cloud_ids: Sequence[int] = FMASK_CLOUD_IDS,
    target_hw: tuple[int, int] | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Convert ``fmask_l2a`` category map (0=null, 1=clear, 2/3/4=cloud/shadow/snow, 5=water) to canonical mask."""
    return map_category_to_cloud_mask(
        fmask_cat,
        cloud_codes=cloud_ids,
        clear_codes=(1, 5),
        nodata_codes=(0, 255),
        target_hw=target_hw,
        device=device,
    )


def additional_cloud_mask(
    blue: torch.Tensor | np.ndarray,
    green: torch.Tensor | np.ndarray,
    red: torch.Tensor | np.ndarray,
    nnir: torch.Tensor | np.ndarray,
    swir1: torch.Tensor | np.ndarray,
    *,
    whiteness_limit: float = const.LIMIT_WHITENESS,
    nir_swir_ratio: float = const.LIMIT_NIR_SWIR_RATIO,
    nodata_val: int = const.Int16_NoData,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Whiteness + NIR/SWIR1 spectral cloud test (requires positive visible & SWIR1 reflectance)."""
    dev = (
        resolve_device(device)
        if device is not None
        else (blue.device if isinstance(blue, torch.Tensor) else torch.device("cpu"))
    )
    b = as_device_tensor(blue, device=dev, dtype=torch.float32)
    g = as_device_tensor(green, device=dev, dtype=torch.float32)
    r = as_device_tensor(red, device=dev, dtype=torch.float32)
    n = as_device_tensor(nnir, device=dev, dtype=torch.float32)
    s1 = as_device_tensor(swir1, device=dev, dtype=torch.float32)

    nd_f = float(nodata_val)
    is_nd = (
        (b == nd_f) | (g == nd_f) | (r == nd_f) | (n == nd_f) | (s1 == nd_f)
        | (~torch.isfinite(b)) | (~torch.isfinite(g)) | (~torch.isfinite(r))
        | (~torch.isfinite(n)) | (~torch.isfinite(s1))
    )

    mean_vis = (b + g + r) / 3.0
    pos_vis = mean_vis > 0.0
    safe_vis = torch.where(pos_vis, mean_vis, 1.0)
    whiteness = ((b - mean_vis).abs() + (g - mean_vis).abs() + (r - mean_vis).abs()) / safe_vis

    pos_s1 = s1 > 0.0
    safe_s1 = torch.where(pos_s1, s1, 1.0)
    ratio = n / safe_s1

    is_cloud = (~is_nd) & pos_vis & pos_s1 & (whiteness < float(whiteness_limit)) & (ratio > float(nir_swir_ratio))
    out = is_cloud.to(torch.uint8)
    return torch.where(is_nd, torch.tensor(const.UInt8_NoData, dtype=torch.uint8, device=dev), out)


def union_cloud_masks(mask_a: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
    """Union two canonical ``uint8`` cloud masks preserving ``255`` (NoData) from either input."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"mask_a shape {tuple(mask_a.shape)} != mask_b shape {tuple(mask_b.shape)}")
    a = mask_a.to(dtype=torch.uint8)
    b = mask_b.to(device=a.device, dtype=torch.uint8)
    is_nd = (a == const.UInt8_NoData) | (b == const.UInt8_NoData)
    is_cld = (a == 1) | (b == 1)
    nd = torch.tensor(const.UInt8_NoData, dtype=torch.uint8, device=a.device)
    return torch.where(is_nd, nd, is_cld.to(torch.uint8))


def write_temp_geotiff(
    path: Path,
    arr: np.ndarray,
    *,
    grid: RasterGrid,
    gdal_dtype: int,
    nodata: int | float | None = 0,
    band_names: Sequence[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_3d = arr[np.newaxis, :, :] if arr.ndim == 2 else arr
    count, h, w = arr_3d.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), w, h, count, gdal_dtype, options=["TILED=YES", "COMPRESS=LZW"]
    )
    if ds is None:
        raise RuntimeError(f"GDAL GTiff Create failed for {path}: {gdal.GetLastErrorMsg()}")
    try:
        ds.SetGeoTransform(grid.geotransform)
        if grid.crs_wkt:
            ds.SetProjection(grid.crs_wkt)
        for i in range(count):
            b = ds.GetRasterBand(i + 1)
            b.WriteArray(arr_3d[i])
            if nodata is not None:
                b.SetNoDataValue(nodata)
            if band_names and i < len(band_names):
                b.SetDescription(band_names[i])
        ds.FlushCache()
    finally:
        ds = None


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def infer_s2_granule_prefix(scene: SceneRecord) -> str:
    for bname in ("B02", "B03", "B04", "B08", "B05", "B11"):
        href = scene.assets.get(bname)
        if href:
            stem = Path(href).stem
            token = f"_{bname}_"
            if token in stem:
                return stem.split(token, 1)[0]
    return f"T{scene.tile}_{scene.sensing_time.strftime('%Y%m%dT%H%M%S')}"


def resolve_scene_n0400(scene: SceneRecord, apply_n0400: bool | None) -> bool:
    if apply_n0400 is not None:
        return bool(apply_n0400)
    baseline = scene.properties.get("baseline") or scene.properties.get("s2:processing_baseline")
    return needs_n0400_offset(
        scene.scene_id,
        baseline=baseline,
        sensing_time=scene.sensing_time,
        xml_path=scene.assets.get("MTD_MSIL2A"),
    )


def run_fmask_isolated(
    scene: SceneRecord,
    *,
    target_hw: tuple[int, int],
    target_grid: RasterGrid,
    angle_grids: S2AngleGrids5km | None = None,
    cld_buffer_pix: int = 5,
    shadow_buffer_pix: int = 5,
    apply_n0400: bool | None = None,
    device: torch.device,
) -> torch.Tensor:
    """Execute ``fmask_l2a.s2mask.do`` inside a temporary shadow ``.SAFE`` without mutating inputs."""
    try:
        from fmask_l2a import s2mask
    except ImportError as exc:
        raise ImportError(
            "Cloud backend 'fmask_scl_union'/'fmask_only' requires 'py-fmask-l2a' (fmask_l2a). "
            "Install it or pass cloud_backend='scl_only' or 'scl_add_union'."
        ) from exc

    use_harm = resolve_scene_n0400(scene, apply_n0400)
    safe_src_str = scene.properties.get("safe_dir") or scene.properties.get("local_dir")
    safe_src = Path(safe_src_str) if safe_src_str else None
    gran_src_str = scene.properties.get("granule_dir")
    src_gran = Path(gran_src_str) if gran_src_str else None

    with tempfile.TemporaryDirectory(prefix="awards_fmask_shadow_") as tmp:
        tmp_path = Path(tmp)
        if safe_src is not None:
            safe_name = safe_src.name
        else:
            safe_name = scene.scene_id if scene.scene_id.upper().endswith(".SAFE") else f"{scene.scene_id}.SAFE"
        shadow_safe = tmp_path / safe_name

        if src_gran is None and safe_src is not None and (safe_src / "GRANULE").is_dir():
            gran_dirs = [d for d in sorted((safe_src / "GRANULE").iterdir()) if d.is_dir()]
            src_gran = gran_dirs[0] if gran_dirs else None
        gran_name = (
            src_gran.name
            if src_gran is not None
            else f"L2A_T{scene.tile}_A000001_{scene.sensing_time.strftime('%Y%m%dT%H%M%S')}"
        )

        sh_gran = shadow_safe / "GRANULE" / gran_name
        sh_r10 = sh_gran / "IMG_DATA" / "R10m"
        sh_r20 = sh_gran / "IMG_DATA" / "R20m"
        sh_r10.mkdir(parents=True, exist_ok=True)
        sh_r20.mkdir(parents=True, exist_ok=True)

        xml_href = scene.assets.get("MTD_TL")
        if xml_href is None and src_gran is not None and (src_gran / "MTD_TL.xml").is_file():
            xml_href = str(src_gran / "MTD_TL.xml")
        if xml_href is None or not Path(xml_href).is_file():
            raise FileNotFoundError(f"Scene {scene.scene_id} requires a local MTD_TL.xml for fmask_l2a.")
        link_or_copy(Path(xml_href), sh_gran / "MTD_TL.xml")

        prefix = infer_s2_granule_prefix(scene)
        r20_grid: RasterGrid | None = None

        for res_tag, band_list, dst_dir in (
            ("10m", const.S2_SR_LIST_10m, sh_r10),
            ("20m", const.S2_SR_LIST_20m, sh_r20),
        ):
            for bname in band_list:
                src_href = scene.assets.get(bname)
                if src_href is None:
                    raise FileNotFoundError(f"Scene {scene.scene_id} missing band {bname!r} required by fmask_l2a.")
                if use_harm:
                    raw_arr, b_grid = read_raster_window(src_href, bands=1)
                    if res_tag == "20m" and r20_grid is None:
                        r20_grid = b_grid
                    # Unsigned uint16 harmonization without clipping bright clouds > 32767.
                    raw_i32 = raw_arr.astype(np.int32)
                    off = int(const.BOA_ADD_OFFSET)
                    harm_u16 = np.where(
                        raw_i32 > off,
                        np.clip(raw_i32 - off, 0, 65535),
                        np.where(raw_i32 == off, 1, 0),
                    ).astype(np.uint16)
                    write_temp_geotiff(
                        dst_dir / f"{prefix}_{bname}_{res_tag}.{const.STR_HARMONIZED}.jp2",
                        harm_u16,
                        grid=b_grid,
                        gdal_dtype=gdal.GDT_UInt16,
                        nodata=0,
                    )
                else:
                    src_p = Path(src_href)
                    dst_f = dst_dir / f"{prefix}_{bname}_{res_tag}.jp2"
                    if src_p.is_file():
                        if res_tag == "20m" and r20_grid is None:
                            r20_grid = inspect_raster(src_p)
                        link_or_copy(src_p, dst_f)
                    else:
                        raw_arr, b_grid = read_raster_window(src_href, bands=1)
                        if res_tag == "20m" and r20_grid is None:
                            r20_grid = b_grid
                        write_temp_geotiff(dst_f, raw_arr.astype(np.uint16), grid=b_grid, gdal_dtype=gdal.GDT_UInt16, nodata=0)

        # Build 4-band angles at 20m resolution (fmask_l2a works at 20m -> 4x less /tmp & RAM).
        angles_file: str | None = None
        if angle_grids is not None:
            if r20_grid is not None:
                ang_grid = r20_grid
            elif abs(target_grid.res[0]) >= 19.0:
                ang_grid = target_grid
            else:
                h_ang = max(1, target_grid.height // 2)
                w_ang = max(1, target_grid.width // 2)
                scale_x = target_grid.width / float(w_ang)
                scale_y = target_grid.height / float(h_ang)
                ang_grid = RasterGrid(
                    height=h_ang,
                    width=w_ang,
                    transform=target_grid.transform * Affine.scale(scale_x, scale_y),
                    crs_wkt=target_grid.crs_wkt,
                    epsg=target_grid.epsg,
                    dtype=np.dtype(np.uint16),
                    nodata=65535,
                )
            h_a, w_a = ang_grid.shape
            vza_m5, vaa_m5 = build_s2_mean_view_angles_5km(angle_grids)
            vaa_up = interpolate_s2_angle_grid(vaa_m5, h_a, w_a, is_azimuth=True, device="cpu").numpy()
            vza_up = interpolate_s2_angle_grid(vza_m5, h_a, w_a, is_azimuth=False, device="cpu").numpy()
            saa_up = interpolate_s2_angle_grid(angle_grids.saa, h_a, w_a, is_azimuth=True, device="cpu").numpy()
            sza_up = interpolate_s2_angle_grid(angle_grids.sza, h_a, w_a, is_azimuth=False, device="cpu").numpy()
            ang_bands: list[np.ndarray] = []
            for a in (vaa_up, vza_up, saa_up, sza_up):
                fin = np.isfinite(a)
                scaled = np.clip(np.rint(np.where(fin, a, 0.0) * 100.0), 0.0, 65534.0)
                ang_bands.append(np.where(fin, scaled, 65535.0).astype(np.uint16))
            ang_stack = np.stack(ang_bands, axis=0)
            angles_path = tmp_path / f"{prefix}_Angles_20m.tif"
            write_temp_geotiff(
                angles_path,
                ang_stack,
                grid=ang_grid,
                gdal_dtype=gdal.GDT_UInt16,
                nodata=65535,
                band_names=(const.ANGLE_VAA_MEAN, const.ANGLE_VZA_MEAN, const.ANGLE_SAA, const.ANGLE_SZA),
            )
            angles_file = str(angles_path)

        out_cat = tmp_path / f"{prefix}_CldFmaskCat_20m.tif"
        with FMASK_LOCK:
            s2mask.do(
                safedir=str(shadow_safe),
                outfile=str(out_cat),
                with_custom_angles=(angles_file is not None),
                angles_file=angles_file,
                cld_buffer_pix=int(cld_buffer_pix),
                shadow_buffer_pix=int(shadow_buffer_pix),
                with_harmonized=use_harm,
            )
        if not out_cat.is_file():
            raise RuntimeError(f"fmask_l2a did not produce expected output mask: {out_cat}")
        cat_arr, _ = read_raster_window(out_cat, bands=1, out_dtype=np.uint8)
        return fmask_cat_to_cloud_mask(cat_arr, target_hw=target_hw, device=device)


def compute_scl_cloud_mask(
    scene: SceneRecord,
    *,
    target_hw: tuple[int, int],
    cloud_labels: Sequence[int] = DEFAULT_SCL_CLOUD_LABELS,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    scl_href = scene.assets.get("SCL")
    if scl_href is None:
        raise FileNotFoundError(f"Scene {scene.scene_id} missing 'SCL' asset.")
    scl_arr, _ = read_raster_window(scl_href, bands=1, out_dtype=np.uint8)
    return scl_to_cloud_mask(scl_arr, cloud_labels=cloud_labels, target_hw=target_hw, device=device)


def compute_scl_add_union_mask(
    scene: SceneRecord,
    *,
    target_hw: tuple[int, int],
    bands: Mapping[str, torch.Tensor] | None = None,
    cloud_labels: Sequence[int] = DEFAULT_SCL_CLOUD_LABELS,
    whiteness_limit: float = const.LIMIT_WHITENESS,
    nir_swir_ratio: float = const.LIMIT_NIR_SWIR_RATIO,
    apply_n0400: bool | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    dev = resolve_device(device)
    m_scl = compute_scl_cloud_mask(scene, target_hw=target_hw, cloud_labels=cloud_labels, device=dev)
    use_harm = resolve_scene_n0400(scene, apply_n0400)

    def load_harmonized_band(bkey: str) -> torch.Tensor:
        if bands is not None and bkey in bands:
            return resample_s2_band(bands[bkey], target_hw, mode="nearest", device=dev)
        href = scene.assets.get(bkey)
        if href is None:
            raise FileNotFoundError(f"Scene {scene.scene_id} missing {bkey!r} for scl_add_union cloud mask.")
        raw_arr, _ = read_raster_window(href, bands=1)
        harm = harmonize_s2_dn(
            raw_arr,
            apply_offset=use_harm,
            preserve_signed=True,
            raw_nodata=0,
            out_nodata=const.Int16_NoData,
            device=dev,
        )
        return resample_s2_band(harm, target_hw, mode="nearest", device=dev)

    m_add = additional_cloud_mask(
        load_harmonized_band("B02"),
        load_harmonized_band("B03"),
        load_harmonized_band("B04"),
        load_harmonized_band("B8A"),
        load_harmonized_band("B11"),
        whiteness_limit=whiteness_limit,
        nir_swir_ratio=nir_swir_ratio,
        nodata_val=const.Int16_NoData,
        device=dev,
    )
    return union_cloud_masks(m_scl, m_add)


def build_cloud_masker(
    backend: str | Callable[..., torch.Tensor | np.ndarray] = "fmask_scl_union",
    *,
    scl_cloud_labels: Sequence[int] = DEFAULT_SCL_CLOUD_LABELS,
    cld_buffer_pix: int = 5,
    shadow_buffer_pix: int = 5,
    apply_n0400: bool | None = None,
    whiteness_limit: float = const.LIMIT_WHITENESS,
    nir_swir_ratio: float = const.LIMIT_NIR_SWIR_RATIO,
) -> tuple[str, Callable[..., torch.Tensor]]:
    """Resolve a Sentinel-2 cloud backend into ``(backend_name, mask_fn)``."""
    if callable(backend):
        custom_name = getattr(backend, "__name__", "external")

        def custom_mask_fn(
            scene: SceneRecord,
            *,
            target_hw: tuple[int, int],
            target_grid: RasterGrid | None = None,
            angle_grids: S2AngleGrids5km | None = None,
            bands: Mapping[str, torch.Tensor] | None = None,
            device: str | torch.device = "cpu",
        ) -> torch.Tensor:
            dev = resolve_device(device)
            res = backend(
                scene,
                target_hw=target_hw,
                target_grid=target_grid,
                angle_grids=angle_grids,
                bands=bands,
                device=dev,
            )
            t = as_device_tensor(res, device=dev)
            work = t.to(torch.int32) if t.dtype == torch.uint16 else t
            if work.is_floating_point():
                finite = torch.isfinite(work)
                rounded = torch.round(torch.where(finite, work, 0.0))
                in_range = finite & (rounded >= 0.0) & (rounded <= 255.0)
                t = torch.where(in_range, rounded, float(const.UInt8_NoData)).to(dtype=torch.uint8)
            else:
                in_range = (work >= 0) & (work <= 255)
                t = torch.where(in_range, work, const.UInt8_NoData).to(dtype=torch.uint8)
            if (t.shape[-2], t.shape[-1]) != (int(target_hw[0]), int(target_hw[1])):
                t = resample_s2_band(t, target_hw, mode="nearest")
            return t

        return custom_name, custom_mask_fn

    key = str(backend).strip().lower()
    labels_t = tuple(int(c) for c in scl_cloud_labels)

    if key == "scl_only":
        def scl_fn(
            scene: SceneRecord,
            *,
            target_hw: tuple[int, int],
            target_grid: RasterGrid | None = None,
            angle_grids: S2AngleGrids5km | None = None,
            bands: Mapping[str, torch.Tensor] | None = None,
            device: str | torch.device = "cpu",
        ) -> torch.Tensor:
            return compute_scl_cloud_mask(scene, target_hw=target_hw, cloud_labels=labels_t, device=device)

        return key, scl_fn

    if key == "scl_add_union":
        def scl_add_fn(
            scene: SceneRecord,
            *,
            target_hw: tuple[int, int],
            target_grid: RasterGrid | None = None,
            angle_grids: S2AngleGrids5km | None = None,
            bands: Mapping[str, torch.Tensor] | None = None,
            device: str | torch.device = "cpu",
        ) -> torch.Tensor:
            return compute_scl_add_union_mask(
                scene,
                target_hw=target_hw,
                bands=bands,
                cloud_labels=labels_t,
                whiteness_limit=whiteness_limit,
                nir_swir_ratio=nir_swir_ratio,
                apply_n0400=apply_n0400,
                device=device,
            )

        return key, scl_add_fn

    if key == "fmask_only":
        def fmask_fn(
            scene: SceneRecord,
            *,
            target_hw: tuple[int, int],
            target_grid: RasterGrid,
            angle_grids: S2AngleGrids5km | None = None,
            bands: Mapping[str, torch.Tensor] | None = None,
            device: str | torch.device = "cpu",
        ) -> torch.Tensor:
            return run_fmask_isolated(
                scene,
                target_hw=target_hw,
                target_grid=target_grid,
                angle_grids=angle_grids,
                cld_buffer_pix=cld_buffer_pix,
                shadow_buffer_pix=shadow_buffer_pix,
                apply_n0400=apply_n0400,
                device=resolve_device(device),
            )

        return key, fmask_fn

    if key == "fmask_scl_union":
        def fmask_scl_fn(
            scene: SceneRecord,
            *,
            target_hw: tuple[int, int],
            target_grid: RasterGrid,
            angle_grids: S2AngleGrids5km | None = None,
            bands: Mapping[str, torch.Tensor] | None = None,
            device: str | torch.device = "cpu",
        ) -> torch.Tensor:
            dev = resolve_device(device)
            m_fmask = run_fmask_isolated(
                scene,
                target_hw=target_hw,
                target_grid=target_grid,
                angle_grids=angle_grids,
                cld_buffer_pix=cld_buffer_pix,
                shadow_buffer_pix=shadow_buffer_pix,
                apply_n0400=apply_n0400,
                device=dev,
            )
            m_scl = compute_scl_cloud_mask(scene, target_hw=target_hw, cloud_labels=labels_t, device=dev)
            return union_cloud_masks(m_fmask, m_scl)

        return key, fmask_scl_fn

    raise ValueError(
        f"Unsupported cloud_backend {backend!r}; expected 'fmask_scl_union', 'scl_only', "
        "'scl_add_union', 'fmask_only', or a callable."
    )
