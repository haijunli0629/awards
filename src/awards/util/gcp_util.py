#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# https://gis.stackexchange.com/questions/293024/downloading-sentinel-2-data-from-google-cloud-storage-with-python
#

import logging
import os
import re

import pandas_gbq
import requests
from google.oauth2 import service_account

from awards.common import func
from awards.gcp.entity import S2Image
from awards.util import file_util

logger = logging.getLogger(__name__)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_URL = 'http://storage.googleapis.com/'
TB_L1C = 'bigquery-public-data.cloud_storage_geo_index.sentinel_2_index'
TB_L2A = 'bigquery-public-data.cloud_storage_geo_index.sentinel_2_sr_index'

_1MB = 1024 * 1024

GCP_URL_REGEX = r"^gs:.*\/(?P<safe_tile>S2.*.SAFE)$"


def query_s2_single_tile(key_json, project, date, tiles, cloud=100., level=1, orbit=''):
    credentials = service_account.Credentials.from_service_account_file(key_json)
    if level == 1:
        table = TB_L1C
    elif level == 2:
        table = TB_L2A
    else:
        raise ValueError("level should be in [1, 2], unsupported level: %s" % level)

    if orbit is None or str(orbit).upper() == 'NONE':
        orbit = ''
    tiles_str = ', '.join("\'{0}\'".format(tile) for tile in tiles)
    sql = f"""
            SELECT mgrs_tile, product_id, sensing_time, cloud_cover, base_url, total_size FROM `{table}` 
                WHERE 
                    mgrs_tile in ({tiles_str}) AND 
                    product_id LIKE '%{orbit}%' AND
                    cloud_cover <= {cloud} AND 
                    product_id like '%{date}%'
                ORDER BY
                    mgrs_tile, product_id, sensing_time ASC
                """
    logger.info("query by sql: %s" % sql)
    df = pandas_gbq.read_gbq(sql, project_id=project, credentials=credentials)
    cnt = len(df)
    good_scenes = []
    total_size = 0.
    for i, row in df.iterrows():
        product_id = row['product_id']
        cloud = float(row['cloud_cover'])
        mgrs_tile = row['mgrs_tile']
        sensing_time = row['sensing_time']
        base_url = row['base_url']
        size = float(row['total_size']) / _1MB
        total_size += size
        logger.debug("%s/%s, product_id: %s, cloud: %0.2f, size: %0.0f MB" % (i + 1, cnt, product_id, cloud, size))
        scene = S2Image(product_id=product_id, mgrs_tile=mgrs_tile, sensing_time=sensing_time,
                        base_url=base_url, total_size=size, cloud_cover=cloud)
        good_scenes.append(scene)
    logger.info("cnt: %s, total_size: %0.2f GB" % (cnt, total_size / 1024))
    return good_scenes


def query_s2(key_json, project, start, end, tiles, cloud=100., level=1, orbit=''):
    credentials = service_account.Credentials.from_service_account_file(key_json)
    if level == 1:
        table = TB_L1C
    elif level == 2:
        table = TB_L2A
    else:
        raise ValueError("level should be in [1, 2], unsupported level: %s" % level)

    if orbit is None or str(orbit).upper() == 'NONE':
        orbit = ''
    tiles_str = ', '.join("\'{0}\'".format(tile) for tile in tiles)
    sql = f"""
            SELECT mgrs_tile, product_id, sensing_time, cloud_cover, source_url, total_size FROM `{table}` 
                WHERE 
                    mgrs_tile in ({tiles_str}) AND 
                    product_id LIKE '%{orbit}%' AND
                    EXTRACT(DATE FROM sensing_time) >= '{start}' AND 
                    EXTRACT(DATE FROM sensing_time) <= '{end}' AND 
                    cloud_cover <= {cloud}
                ORDER BY
                    mgrs_tile, product_id, EXTRACT(DATE FROM sensing_time) ASC
                """
    logger.info("query by sql: %s" % sql)
    df = pandas_gbq.read_gbq(sql, project_id=project, credentials=credentials)
    cnt = len(df)
    good_scenes = []
    total_size = 0.
    for i, row in df.iterrows():
        product_id = row['product_id']
        cloud = float(row['cloud_cover'])
        mgrs_tile = row['mgrs_tile']
        sensing_time = row['sensing_time']
        # base_url = row['base_url']
        # updated, 2025/10/01, to use the bigquery-public-data.cloud_storage_geo_index.sentinel_2_index
        base_url = row['source_url']
        size = float(row['total_size']) / _1MB
        total_size += size
        logger.debug("%s/%s, product_id: %s, cloud: %0.2f, size: %0.0f MB" % (i + 1, cnt, product_id, cloud, size))
        scene = S2Image(product_id=product_id, mgrs_tile=mgrs_tile, sensing_time=sensing_time,
                        base_url=base_url, total_size=size, cloud_cover=cloud)
        good_scenes.append(scene)
    logger.info("cnt: %s, total_size: %0.2f GB" % (cnt, total_size / 1024))
    return good_scenes


def query_s2_by_product_ids(key_json, project, product_ids, level=1):
    credentials = service_account.Credentials.from_service_account_file(key_json)
    if level == 1:
        table = TB_L1C
    elif level == 2:
        table = TB_L2A
    else:
        raise ValueError("level should be in [1, 2], unsupported level: %s" % level)

    product_ids_str = ', '.join("\'{0}\'".format(product_id) for product_id in product_ids)
    sql = f"""
            SELECT * FROM `{table}` 
                WHERE 
                    product_id in ({product_ids_str})
                ORDER BY
                    mgrs_tile, product_id, sensing_time ASC
                """
    logger.info("query by sql: %s" % sql)
    df = pandas_gbq.read_gbq(sql, project_id=project, credentials=credentials)
    cnt = len(df)
    good_scenes = []
    total_size = 0.
    for i, row in df.iterrows():
        product_ids = row['product_id']
        cloud = float(row['cloud_cover'])
        mgrs_tile = row['mgrs_tile']
        sensing_time = row['sensing_time']
        base_url = row['base_url']
        size = float(row['total_size']) / _1MB
        total_size += size
        logger.debug("%s/%s, product_id: %s, cloud: %0.2f, size: %0.0f MB" % (i + 1, cnt, product_ids, cloud, size))
        scene = S2Image(product_id=product_ids, mgrs_tile=mgrs_tile, sensing_time=sensing_time,
                        base_url=base_url, total_size=size, cloud_cover=cloud)
        good_scenes.append(scene)
    logger.info("cnt: %s, total_size: %0.2f GB" % (cnt, total_size / 1024))
    return good_scenes


def download_file(url, dst_name, overwrite=False):
    if os.path.exists(dst_name) and not overwrite:
        logger.warning("Skipping, already exists: %s" % dst_name)
        return
    try:
        data = requests.get(url, stream=True)
        with open(dst_name, 'wb') as out_file:
            for chunk in data.iter_content(chunk_size=100 * 100):
                out_file.write(chunk)
    except Exception as exp:
        logger.error("Download failed for url: %s" % url.split('/')[-1])
        logger.exception(exp)
    return


def gsutil_cp(src, dst, overwrite=False):
    # https://cloud.google.com/storage/docs/gsutil/addlhelp/TopLevelCommandLineOptions
    # gsutl -m -q : run in parallel and in quiet mode
    if overwrite:
        cmd = ["gsutil", "-m", "cp", "-r", src, dst]
        # cmd = ["gsutil", "-q", "cp", "-r", src, dst]
        # cmd = ["gsutil", "cp", "-r", src, dst]
    else:
        cmd = ["gsutil", "-m", "cp", "-n", "-r", src, dst]
        # cmd = ["gsutil", "-q", "cp", "-n", "-r", src, dst]
        # cmd = ["gsutil", "cp", "-n", "-r", src, dst]
    func.run_cmd(cmd)
    return True


def gsutil_rsync(src, dst, overwrite=False, parallel=True):
    # https://cloud.google.com/storage/docs/gsutil/addlhelp/TopLevelCommandLineOptions
    # gsutl -m -q : run in parallel and in quiet mode
    skip_pattern = '.*.R60m.*|.*.rep_info.*|.*.gml|.*QI_DATA.*|DATASTRIP|.*.AUX_DATA.*|rep_info|.*WVP.*|.*TCI.*|manifest.safe|INSPIRE.xml|.*B02_20m.jp2|.*B03_20m.jp2|.*B04_20m.jp2|.*AOT_20m.jp2'
    if overwrite:
        if parallel:
            cmd = ["ionice -c 2 -n 7", "gsutil", "-m", "-i", "rsync", "-x", skip_pattern, "-r", src, dst]
        else:
            cmd = ["ionice -c 2 -n 7", "gsutil", "-i", "rsync", "-x", skip_pattern, "-r", src, dst]
    else:
        if parallel:
            cmd = ["gsutil", "-m", "rsync", "-x", skip_pattern, "-r", src, dst]
        else:
            cmd = ["gsutil", "rsync", "-x", skip_pattern, "-r", src, dst]
    func.run_cmd(cmd)
    return True


def _make_safe_dirs(scene, outpath):
    scene_name = os.path.basename(scene)
    scene_path = os.path.join(outpath, scene_name)
    manifest = os.path.join(scene_path, 'manifest.safe')
    manifest_url = scene + '/manifest.safe'
    if os.path.exists(manifest):
        os.remove(manifest)
    download_file(manifest_url, manifest, overwrite=True)

    with open(manifest, 'r') as f:
        manifest_lines = f.read().split()

    download_links = []
    load_this = False
    for line in manifest_lines:
        if 'href' in line:
            regexp = re.compile(r'href=\"(?P<href>.*)\"')
            re_match = regexp.match(line)
            online_path = re_match.group('href')[1:]
            # online_path = line[7:line.find('><') - 2]
            tile = scene_name.split('_')[-2]
            if online_path.startswith('/GRANULE/'):
                if '_' + tile + '_' in online_path:
                    load_this = True
            else:
                load_this = True
            if load_this:
                local_path = os.path.join(scene_path, *online_path.split('/')[1:])
                online_path = scene + online_path
                download_links.append((online_path, local_path))
        load_this = False

    for extra_dir in ('AUX_DATA', 'HTML'):
        if not os.path.exists(os.path.join(scene_path, extra_dir)):
            os.makedirs(os.path.join(scene_path, extra_dir))

    return download_links


def download_s2(scene: S2Image, dst, overwrite=False):
    scene_url = scene.base_url.replace('gs://', BASE_URL)
    scene_name = scene_url.split('/')[-1]
    scene_path = os.path.join(dst, scene_name)
    if not os.path.exists(scene_path):
        file_util.mkdir(scene_path)
    logger.info("Downloading scene: %s" % scene_name)
    download_links = sorted(_make_safe_dirs(scene_url, dst))
    for link in download_links:
        url = link[0]
        dst_name = link[1]
        if not os.path.exists(os.path.dirname(dst_name)):
            file_util.mkdir_for_file(dst_name)
        if overwrite:
            file_util.rmdir(dst_name)
        if dst_name.endswith('.jp2'):
            logger.info('...*{b}'.format(b=dst_name.split('_')[-1]))
        if download_file(url, dst_name, overwrite) is False:
            logger.error('...{f} failed to download! Download for this scene is cancelled here!'.format(f=url))
            return
    logger.info('...done')


def download_s2_by_gsutil_cp(scene: S2Image, dst, overwrite=False, with_parallel=True):
    file_util.mkdir(dst)
    src = scene.base_url
    success = gsutil_cp(src, dst, overwrite)
    if not success:
        logger.error("%s failed to download! Download for this scene is cancelled here!" % src)
        return
    logger.debug("download_s2_by_gsutil_cp done, dst: %s" % dst)


def download_s2_by_gsutil_rsync(scene: S2Image, dst, overwrite=False, parallel=True):
    file_util.mkdir(dst)
    src = scene.base_url
    success = gsutil_rsync(src, dst, overwrite, parallel)
    if not success:
        logger.error("%s failed to download! Download for this scene is cancelled here!" % src)
        return
    logger.debug("download_s2_by_gsutil_rsync done, dst: %s" % dst)


def parse_safe_name_from_gs_url(url):
    return re.search(GCP_URL_REGEX, url).group('safe_tile')
