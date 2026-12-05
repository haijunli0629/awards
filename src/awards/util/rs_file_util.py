#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import os
import pathlib
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import List
from xml.dom.minidom import parse

import lxml.etree
import numpy as np
import pandas as pd
from osgeo import gdalconst, osr

from awards.common import const
from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.composite.core.strategy import CompositeFrequency, CompositeRule
from awards.util import comp_util, file_util
from awards.util.time_util import TimeUtil

logger = logging.getLogger(__name__)

# --------------------------------------------- S2 -----------------------------------
# S2B_MSIL2A_20220321T163859_N0400_R126_T16TDM_20220321T211528.SAFE
S2_SAFE_REGEX = r"(?P<mission>S2[A|B|C])_MSI(?P<level>.*)_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})T(?P<time>\d{6})_" \
             r"(?P<baseline>N\d{4})_(?P<orbit>R\d{3})_T(?P<tile>[\d|\w]{5})_.*.SAFE"

S2_IMG_REGEX = r"T(?P<tile>[\d|\w]{5})_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})T(?P<time>\d{6})_(?P<band>[\w|\d]*)_" \
            r"(?P<resolution>\d{2}m).*"

S2_COMP_IMG_REGEX = r"(?P<tile>[\d|\w]{5}).(?P<frequency>CF_.*).(?P<resolution>\d{2}m).(?P<year>\d{4})." \
                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).tif"

S2_COMP_IMG_REGEX_20m = r"(?P<tile>[\d|\w]{5}).(?P<frequency>CF_.*).(?P<resolution>\d{2}m).(?P<year>\d{4})." \
                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).20m.tif"

S2_DEG_COMP_IMG_REGEX = r"S2.(?P<tile>[\d|\w]{7}).(?P<frequency>CF_.*).(?P<resolution>\d{2}m).(?P<year>\d{4})." \
                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).tif"

# TMP CODE
# S2_DEG_COMP_IMG_REGEX = r"S2.(?P<tile>[\d|\w]{7}).(?P<frequency>CF_.*).(?P<resolution>\d{2}m).(?P<year>\d{4})." \
#                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).*m.tif"

S2_DEG_COMP_IMG_REGEX_20m = r"S2.(?P<tile>[\d|\w]{7}).(?P<frequency>CF_.*).(?P<resolution>\d{2}m).(?P<year>\d{4})." \
                     r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).20m.tif"

S2_SIMPLE_BAND_NAME_REGEX = r"(?P<band>(NBAR_)?B[\d\w]{2}).*"

#------------------------------------------------ hls V2.0 -------------------
# HLS.L30.T21KWP.2021004T134141.v2.0
HLS_DIR_REGEX = r"HLS.(?P<sensor>[A-Z]\d{2}).T(?P<tile>\d{2}[A-Z]{3}).(?P<year>\d{4})(?P<doy>\d{3})T(?P<time>\d{6}).v2.0"

# HLS.L30.T21KWP.2021004T134141.v2.0.B01.tif
HLS_IMG_REGEX = r"HLS.(?P<sensor>[A-Z]\d{2}).T(?P<tile>\d{2}[A-Z]{3}).(?P<year>\d{4})(?P<doy>\d{3})T(?P<time>\d{6}).v2.0." \
                r"(?P<band>[a-zA-Z0-9]+).tif"
HLS_COMP_IMG_REGEX = r"HLS.(?P<sensor>[A-Z]\d{2}).T(?P<tile>\d{2}[A-Z]{3}).(?P<frequency>CF_.*).(?P<year>\d{4})." \
                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).tif"
HLS_DEG_COMP_IMG_REGEX = r"HLS.(?P<sensor>[A-Z]\d{2}).(?P<tile>[\d|\w]{7}).(?P<frequency>CF_.*).(?P<year>\d{4})." \
                      r"(?P<nth>\d{2}).(?P<band>[\w|\d]*).tif"


# ------------------------------------------------------ sentinel-2
class S2SafeDirUtil:

    @staticmethod
    def parse_tile(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('tile')

    @staticmethod
    def parse_mission(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('mission')

    @staticmethod
    def parse_level(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('level')

    @staticmethod
    def parse_year(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('year')

    @staticmethod
    def parse_month(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('month')

    @staticmethod
    def parse_day(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('day')

    @staticmethod
    def parse_baseline(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('baseline')

    @staticmethod
    def parse_orbit(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group('orbit')

    @staticmethod
    def check_safe_on_esa(filepath):
        dirname = file_util.get_filename_in_path(filepath)

    @staticmethod
    def get_s2_filename_prefix_in_tile_dir(indir, suffix="_AOT_10m.jp2"):
        filepath = file_util.get_first_filename(indir, suffix)
        # T51TYN_20190506T022551_AOT_60m.jp2
        filename = file_util.get_filename_in_path(filepath)
        parts = filename.split('_')
        prefix = "{0}_{1}".format(parts[0], parts[1])
        return prefix

    @staticmethod
    def parse_doy(filepath):
        matches = re.search(S2_SAFE_REGEX, filepath)
        year = matches.group('year')
        month = matches.group('month')
        day = matches.group('day')
        return TimeUtil.date_to_day_of_year(year, month, day)

    @staticmethod
    def list_by_month(infiles: List, year: int, month: int):
        res = []
        year_str = "%04d" % int(year)
        month_str = "%02d" % int(month)
        for filepath in infiles:
            matches = re.search(S2_SAFE_REGEX, filepath)
            parsed_year = matches.group('year')
            parsed_month = matches.group('month')
            if year_str == parsed_year and month_str == parsed_month:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_year(infiles: List, year: int):
        res = []
        year_str = "%04d" % int(year)
        for filepath in infiles:
            matches = re.search(S2_SAFE_REGEX, filepath)
            parsed_year = matches.group('year')
            if year_str == parsed_year:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_interval(infiles: List, interval: int, nth: int):
        res = []
        for filepath in infiles:
            doy = S2SafeDirUtil.parse_doy(filepath)
            parsed_nth = TimeUtil.nth_of_interval(doy, interval)
            if nth == parsed_nth:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_comp_rule(infiles: List, rule: CompositeRule, nth: int):
        doy_range = comp_util.get_doy_range(rule, nth)
        res = []
        for filepath in infiles:
            doy = S2SafeDirUtil.parse_doy(filepath)
            if doy in doy_range:
                res.append(filepath)
        return res

    @staticmethod
    def _sort_key(filepath):
        m = re.search(S2_SAFE_REGEX, filepath)
        if m:
            return (int(m.group('year')), int(m.group('month')), int(m.group('day')), m.group('time'), os.path.basename(filepath))
        return (0, 0, 0, "", os.path.basename(filepath))

    @staticmethod
    def list_by_comp_freq(infiles: List, freq: CompositeFrequency, year: int, nth: int):
        comp_rule = CompositeRule.get_rule(freq)
        if freq == CompositeFrequency.CF_1_Year:
            res = S2SafeDirUtil.list_by_year(infiles, year)
        elif freq == CompositeFrequency.CF_1_Month:
            res = S2SafeDirUtil.list_by_month(infiles, year, nth)
        elif freq in (CompositeFrequency.CF_3_Month,
                      CompositeFrequency.CF_2_Week,
                      CompositeFrequency.CF_15_Day,
                      CompositeFrequency.CF_10_Day,
                      CompositeFrequency.CF_1_Week,
                      CompositeFrequency.CF_1_Day):
            year_files = S2SafeDirUtil.list_by_year(infiles, year)
            res = S2SafeDirUtil.list_by_comp_rule(year_files, comp_rule, nth)
        else:
            raise ValueError(f"unsupported composite frequency: {freq}")
        return sorted(res, key=S2SafeDirUtil._sort_key)


class S2DegCompImgUtil:
    """ 15TVF.CF_1_Month.10m.2019.07.NBAR_B07.tif """
    @staticmethod
    def parse_tile(filepath):
        if "20m" in filepath:
            return re.search(S2_DEG_COMP_IMG_REGEX_20m, filepath).group('tile')
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_frequency(filepath):
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('frequency')

    @staticmethod
    def parse_band(filepath):
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('band')

    @staticmethod
    def parse_year(filepath):
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('year')

    @staticmethod
    def parse_nth(filepath):
        """ composite nth of interval"""
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('nth')

    @staticmethod
    def parse_resolution(filepath):
        return re.search(S2_DEG_COMP_IMG_REGEX, filepath).group('resolution')


class HlsDegCompImgUtil:
    """ HLS.S24W057.CF_1_Week.2021.08.Nnir.tif """
    @staticmethod
    def parse_tile(filepath):
        return re.search(HLS_DEG_COMP_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_frequency(filepath):
        return re.search(HLS_DEG_COMP_IMG_REGEX, filepath).group('frequency')

    @staticmethod
    def parse_band(filepath):
        return re.search(HLS_DEG_COMP_IMG_REGEX, filepath).group('band')

    @staticmethod
    def parse_year(filepath):
        return re.search(HLS_DEG_COMP_IMG_REGEX, filepath).group('year')

    @staticmethod
    def parse_nth(filepath):
        """ composite nth of interval"""
        return re.search(HLS_DEG_COMP_IMG_REGEX, filepath).group('nth')


class S2CompImgUtil:
    """ 15TVF.CF_1_Month.10m.2019.07.NBAR_B07.tif """
    @staticmethod
    def parse_tile(filepath):
        if "20m" in filepath:
            return re.search(S2_COMP_IMG_REGEX_20m, filepath).group('tile')
        return re.search(S2_COMP_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_frequency(filepath):
        return re.search(S2_COMP_IMG_REGEX, filepath).group('frequency')

    @staticmethod
    def parse_band(filepath):
        return re.search(S2_COMP_IMG_REGEX, filepath).group('band')

    @staticmethod
    def parse_year(filepath):
        return re.search(S2_COMP_IMG_REGEX, filepath).group('year')

    @staticmethod
    def parse_nth(filepath):
        """ composite nth of interval"""
        return re.search(S2_COMP_IMG_REGEX, filepath).group('nth')

    @staticmethod
    def parse_resolution(filepath):
        return re.search(S2_COMP_IMG_REGEX, filepath).group('resolution')

    @staticmethod
    def build_path(sensor="", year=None, tile=None):
        return tile

    @staticmethod
    def parse_comp_interval_suffix(filename):
        # S2.51TYN.CF_1_Month.10m.2019.04.B02.tif
        parts = filename.split('.')
        if filename.startswith("S2.") or filename.startswith("HLS."):
            tmp_suffix = parts[2:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        else:
            tmp_suffix = parts[1:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix = ".".join(tmp_suffix)
        interval_str = ".".join(parts[3:5])  # year.interval -> 2019.04
        n = len(parts)
        tmp_parts = parts[1:n - 2]  # suffix -> CF_1_Month.10m.2019.04
        comp_interval_suffix = '.'.join(tmp_parts)
        return suffix, interval_str, comp_interval_suffix

    @staticmethod
    def parse_file_prefix_with_year(self, filename):
        raise ValueError("not implemented.")


class S2ImgUtil:
    @staticmethod
    def parse_simple_band_name(a_str):
        band = re.search(S2_SIMPLE_BAND_NAME_REGEX, a_str).group("band")
        return band

    @staticmethod
    def parse_sensor(filepath):
        raise ValueError("unsupported")

    @staticmethod
    def parse_granule(filepath):
        return re.search(S2_SAFE_REGEX, filepath).group(0)     # group 0 to match the full regex string

    @staticmethod
    def parse_tile(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_band(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('band')

    @staticmethod
    def parse_year(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('year')

    @staticmethod
    def parse_month(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('month')

    @staticmethod
    def parse_day(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('day')

    @staticmethod
    def parse_doy(filepath):
        matches = re.search(S2_IMG_REGEX, filepath)
        year = matches.group('year')
        month = matches.group('month')
        day = matches.group('day')
        return TimeUtil.date_to_day_of_year(year, month, day)

    @staticmethod
    def parse_date(filepath):
        matches = re.search(S2_IMG_REGEX, filepath)
        year = matches.group('year')
        month = matches.group('month')
        day = matches.group('day')
        return year + month + day

    @staticmethod
    def get_filename_prefix(filename):
        parts = filename.split('_')
        prefix = "{0}_{1}".format(parts[0], parts[1])
        return prefix

    @staticmethod
    def parse_resolution(filepath):
        return re.search(S2_IMG_REGEX, filepath).group('resolution')

    @staticmethod
    def list_by_month(infiles: List, year: int, month: int):
        res = []
        year_str = "%04d" % int(year)
        month_str = "%02d" % int(month)
        for filepath in infiles:
            matches = re.search(S2_IMG_REGEX, filepath)
            parsed_year = matches.group('year')
            parsed_month = matches.group('month')
            if year_str == parsed_year and month_str == parsed_month:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_year(infiles: List, year: int):
        res = []
        year_str = "%04d" % int(year)
        for filepath in infiles:
            matches = re.search(S2_IMG_REGEX, filepath)
            parsed_year = matches.group('year')
            if year_str == parsed_year:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_interval(infiles: List, interval: int, nth: int):
        res = []
        for filepath in infiles:
            doy = S2ImgUtil.parse_doy(filepath)
            parsed_nth = TimeUtil.nth_of_interval(doy, interval)
            if nth == parsed_nth:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_comp_rule(infiles: List, rule: CompositeRule, nth: int):
        doy_range = comp_util.get_doy_range(rule, nth)
        res = []
        for filepath in infiles:
            doy = S2ImgUtil.parse_doy(filepath)
            if doy in doy_range:
                res.append(filepath)
        return res

    @staticmethod
    def _sort_key(filepath):
        m = re.search(S2_IMG_REGEX, filepath)
        if m:
            return (int(m.group('year')), int(m.group('month')), int(m.group('day')), m.group('time'), os.path.basename(filepath))
        return (0, 0, 0, "", os.path.basename(filepath))

    @staticmethod
    def list_by_comp_freq(infiles: List, freq: CompositeFrequency, year: int, nth: int):
        comp_rule = CompositeRule.get_rule(freq)
        if freq == CompositeFrequency.CF_1_Year:
            res = S2ImgUtil.list_by_year(infiles, year)
        elif freq == CompositeFrequency.CF_1_Month:
            res = S2ImgUtil.list_by_month(infiles, year, nth)
        elif freq in (CompositeFrequency.CF_3_Month,
                      CompositeFrequency.CF_2_Week,
                      CompositeFrequency.CF_15_Day,
                      CompositeFrequency.CF_10_Day,
                      CompositeFrequency.CF_1_Week,
                      CompositeFrequency.CF_1_Day):
            year_files = S2ImgUtil.list_by_year(infiles, year)
            res = S2ImgUtil.list_by_comp_rule(year_files, comp_rule, nth)
        else:
            raise ValueError(f"unsupported composite frequency: {freq}")
        return sorted(res, key=S2ImgUtil._sort_key)


class S2MetaUtil:
    INT_R10M = 10
    CNT_5KM_ANGLE = 23

    @staticmethod
    def xml_read(xml_file):
        if not pathlib.Path(xml_file).is_file():
            raise ValueError('xmlfile not exists: %s' % xml_file)
        tree = lxml.etree.parse(str(xml_file))
        root = tree.getroot()
        return root

    @staticmethod
    def parse_cloud_coverage(xml_file):
        # MTD_MSIL2A.xml
        dom = parse(xml_file)
        items = dom.getElementsByTagName('Cloud_Coverage_Assessment')
        value = items[0].firstChild.nodeValue
        return float(value)

    @staticmethod
    def parse_num_lost_packets(xml_file):
        # MTD_DS.xml
        dom = parse(xml_file)
        items = dom.getElementsByTagName('NUMBER_OF_LOST_PACKETS')
        value = items[0].firstChild.nodeValue
        return int(value)

    @staticmethod
    def parse_general_quality(xml_file):
        # SAFE/MTD_MSIL2A.xml
        dom = parse(xml_file)
        items = dom.getElementsByTagName('quality_check')
        for item in items:
            attr = item.getAttribute("checkType")
            if attr == "GENERAL_QUALITY":
                return item.firstChild.nodeValue
        return None

    @staticmethod
    def get_img_base_info(xml_file, resolution=INT_R10M):
        # Parse the XML file
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Find the angles
        for child in root:
            if child.tag[-14:] == 'Geometric_Info':
                geoinfo = child

        for segment in geoinfo:
            if segment.tag == 'Tile_Geocoding':
                frame = segment

        for box in frame:
            if box.tag == 'HORIZONTAL_CS_CODE':
                # EPSG:32650
                proj_code = int(box.text.strip().split(':')[1])
                proj_srs = osr.SpatialReference()
                proj_srs.ImportFromEPSG(proj_code)
            if box.tag == 'Size' and box.attrib['resolution'] == str(resolution):
                for field in box:
                    if field.tag == 'NROWS':
                        nrows = int(field.text)
                    if field.tag == 'NCOLS':
                        ncols = int(field.text)
            if box.tag == 'Geoposition' and box.attrib['resolution'] == str(resolution):
                for field in box:
                    if field.tag == 'ULX':
                        ulx = float(field.text)
                    if field.tag == 'ULY':
                        uly = float(field.text)
                    if field.tag == 'XDIM':
                        xdim = float(field.text)
                    if field.tag == 'YDIM':
                        ydim = float(field.text)
                geo_trans = (ulx, xdim, 0.0, uly, 0.0, ydim)
        img_base_info = ImgBasicInfo(file=None, width=ncols, height=nrows, geos=geo_trans, proj=proj_srs.ExportToWkt(),
                                     gdal_dtype=gdalconst.GDT_Float32, dtype=float)
        return img_base_info

    @staticmethod
    def get_solar_angles(xml_file):
        # Parse the XML file
        tree = ET.parse(xml_file)
        root = tree.getroot()
        # Find the angles
        for child in root:
            if child.tag[-14:] == 'Geometric_Info':
                geoinfo = child
        for segment in geoinfo:
            if segment.tag == 'Tile_Angles':
                angles = segment
        # dataframes of solar zenith angle, solar azimuth angle
        df_sza = pd.DataFrame(columns=np.arange(S2MetaUtil.CNT_5KM_ANGLE))
        df_saa = pd.DataFrame(columns=np.arange(S2MetaUtil.CNT_5KM_ANGLE))
        for angle in angles:
            if angle.tag == 'Sun_Angles_Grid':
                for bset in angle:
                    if bset.tag == 'Zenith':
                        zenith = bset
                    if bset.tag == 'Azimuth':
                        azimuth = bset
                for field in zenith:
                    if field.tag == 'Values_List':
                        zvallist = field
                for field in azimuth:
                    if field.tag == 'Values_List':
                        avallist = field
                for rindex in range(len(zvallist)):
                    zvalrow = zvallist[rindex]
                    avalrow = avallist[rindex]
                    zvalues = zvalrow.text.split(' ')
                    avalues = avalrow.text.split(' ')
                    df_sza.loc[rindex] = zvalues
                    df_saa.loc[rindex] = avalues
        # https://forum.step.esa.int/t/generate-view-angles-from-metadata-sentinel-2/5598/3
        # 5km * 23 pixel, but S2 granule is 110km, we only need 22 pixel, remove last row/column
        # but here we always read all 23*23 pixels, and we could choose to use 22 or 23 pixels for interpolation later.
        # drop last row
        # df_sza = df_sza[:-1]
        # df_saa = df_saa[:-1]
        # # drop last column
        # df_sza = df_sza.iloc[:, :-1]
        # df_saa = df_saa.iloc[:, :-1]
        return df_sza, df_saa

    @staticmethod
    def get_simple_tile_base(xml):
        # <PVI_FILENAME>GRANULE/L2A_T52UCV_A011226_20190501T022557/QI_DATA/T52UCV_20190501T022559_PVI.jp2</PVI_FILENAME>
        tree = ET.parse(xml)
        pvi_segment = tree.findall('*/PVI_FILENAME')[0]
        pvi_filename = os.path.basename(pvi_segment.text.strip())
        parts = pvi_filename.split('_')
        return parts[0] + "_" + parts[1]

    @staticmethod
    def get_view_angles(xmlfile, processing_level="Level-2A"):
        """ @See https://github.com/hevgyrt/safe_to_netcdf/blob/master/s2_reader_and_NetCDF_converter.py
            Method for reading view angles from Sentinel-2
            return: (vza_dict, vaa_dict)
                band index is the key in the dict
                @see const.S2_BANDS_ORDER
        """
        vza_dict = defaultdict(list)
        vaa_dict = defaultdict(list)
        root = S2MetaUtil.xml_read(xmlfile)

        angles_view_list = root.findall('.//Tile_Angles')[0]
        # angle_step = float(root.findall('.//COL_STEP')[0].text)  # m
        # col_step = float(root.findall('.//ROW_STEP')[0].text)  # m
        # nx = int(root.xpath(str(
        #     '//n1:{}_Tile_ID/n1:Geometric_Info/Tile_Geocoding/Size[@resolution=10]/NROWS'.format(
        #         processing_level)), namespaces=root.nsmap)[0].text)  # nb of rows
        # ny = int(root.xpath(str(
        #     '//n1:{}_Tile_ID/n1:Geometric_Info/Tile_Geocoding/Size[@resolution=10]/NCOLS'.format(
        #         processing_level)), namespaces=root.nsmap)[0].text)  # nb of columns
        # spatial_resolution = 10
        # angle_len = int(math.ceil(nx * spatial_resolution / angle_step))

        # here we always read all 23*23 pixels, and we could choose to use 22 or 23 pixels for interpolation later.
        angle_len = S2MetaUtil.CNT_5KM_ANGLE
        incidence_angles_list = angles_view_list.findall('Viewing_Incidence_Angles_Grids')

        # View angles
        counter_angle = 0
        for band_id, band_name in const.S2_BANDS_ORDER.items():
            tmp_view_zenith = np.zeros((angle_len, angle_len), dtype=np.float64)
            tmp_view_azimuth = np.zeros((angle_len, angle_len), dtype=np.float64)
            tmp_view_zenith[:] = np.nan
            tmp_view_azimuth[:] = np.nan
            for incidence_angles in incidence_angles_list:
                if int(incidence_angles.attrib['bandId']) == band_id:
                    # print('\t',incidence_angles.attrib)
                    for angle in incidence_angles:
                        values_list = angle.find('Values_List')
                        counter_entry = 0
                        # here we always read all 23*23 pixels,
                        # and we could choose to use 22 or 23 pixels for interpolation later.
                        for value_entry in values_list:
                            if angle.tag == 'Zenith':
                                tmp_angle = np.array([float(i) for i in value_entry.text.split()])
                                tmp_view_zenith[counter_entry, np.isnan(tmp_angle) == False] = \
                                    tmp_angle[np.isnan(tmp_angle) == False]
                                counter_entry += 1
                            if angle.tag == 'Azimuth':
                                tmp_angle = np.array([float(i) for i in value_entry.text.split()])
                                tmp_view_azimuth[counter_entry, np.isnan(tmp_angle) == False] = \
                                    tmp_angle[np.isnan(tmp_angle) == False]
                                counter_entry += 1
                        # for value_entry in values_list[0:-1]:  # we only need 22 pixels in 5km
                        #     if angle.tag == 'Zenith':
                        #         tmp_angle = np.array([float(i) for i in value_entry.text.split()])[0:-1]
                        #         tmp_view_zenith[counter_entry, np.isnan(tmp_angle) == False] = \
                        #             tmp_angle[np.isnan(tmp_angle) == False]
                        #         counter_entry += 1
                        #     if angle.tag == 'Azimuth':
                        #         tmp_angle = np.array([float(i) for i in value_entry.text.split()])[0:-1]
                        #         tmp_view_azimuth[counter_entry, np.isnan(tmp_angle) == False] = \
                        #             tmp_angle[np.isnan(tmp_angle) == False]
                        #         counter_entry += 1
                    counter_angle += 1
                vza_dict[band_name] = tmp_view_zenith
                vaa_dict[band_name] = tmp_view_azimuth

        return vza_dict, vaa_dict


# -------------------------------------------------------- HLS V2.0
class HlsDirUtil:

    @staticmethod
    def build_path(sensor, year, tile):
        path = f"{sensor}/{year}/{tile[0:2]}/{tile[2]}/{tile[3]}/{tile[4]}"
        return path

    @staticmethod
    def parse_sensor(filepath):
        return re.search(HLS_DIR_REGEX, filepath).group('sensor')

    @staticmethod
    def parse_tile(filepath):
        return re.search(HLS_DIR_REGEX, filepath).group('tile')

    @staticmethod
    def parse_year(filepath):
        return int(re.search(HLS_DIR_REGEX, filepath).group('year'))

    @staticmethod
    def parse_doy(filepath):
        return int(re.search(HLS_DIR_REGEX, filepath).group('doy'))

    @staticmethod
    def parse_month(filepath):
        year = HlsDirUtil.parse_year(filepath)
        doy = HlsDirUtil.parse_doy(filepath)
        month = TimeUtil.month_from_doy(year, doy)
        return month

    @staticmethod
    def list_by_doy(infiles: List, year: int, doy: int):
        res = []
        for filepath in infiles:
            parsed_year = HlsDirUtil.parse_year(filepath)
            parsed_doy = HlsDirUtil.parse_doy(filepath)
            if year == parsed_year and doy == parsed_doy:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_month(infiles: List, year: int, month: int):
        res = []
        for filepath in infiles:
            parsed_year = HlsDirUtil.parse_year(filepath)
            parsed_month = HlsDirUtil.parse_month(filepath)
            if year == parsed_year and month == parsed_month:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_year(infiles: List, year: int):
        res = []
        year_str = "%04d" % int(year)
        for filepath in infiles:
            matches = re.search(HLS_DIR_REGEX, filepath)
            parsed_year = matches.group('year')
            if year_str == parsed_year:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_comp_rule(infiles: List, rule: CompositeRule, nth: int):
        doy_range = comp_util.get_doy_range(rule, nth)
        res = []
        for filepath in infiles:
            doy = HlsDirUtil.parse_doy(filepath)
            if doy in doy_range:
                res.append(filepath)
        return res

    @staticmethod
    def _sort_key(filepath):
        m = re.search(HLS_DIR_REGEX, filepath)
        if m:
            return (int(m.group('year')), int(m.group('doy')), m.group('time'), m.group('sensor'), m.group('tile'))
        return (0, 0, "", "", os.path.basename(filepath))

    @staticmethod
    def list_by_comp_freq(infiles: List, freq: CompositeFrequency, year: int, nth: int):
        comp_rule = CompositeRule.get_rule(freq)
        if freq == CompositeFrequency.CF_1_Year:
            res = HlsDirUtil.list_by_year(infiles, year)
        elif freq == CompositeFrequency.CF_1_Month:
            res = HlsDirUtil.list_by_month(infiles, year, nth)
        elif freq in (CompositeFrequency.CF_3_Month,
                      CompositeFrequency.CF_2_Week,
                      CompositeFrequency.CF_15_Day,
                      CompositeFrequency.CF_10_Day,
                      CompositeFrequency.CF_1_Week,
                      CompositeFrequency.CF_1_Day):
            year_files = HlsDirUtil.list_by_year(infiles, year)
            res = HlsDirUtil.list_by_comp_rule(year_files, comp_rule, nth)
        else:
            raise ValueError(f"unsupported composite frequency: {freq}")
        return sorted(res, key=HlsDirUtil._sort_key)

    @staticmethod
    def normalize_tile(tile: str) -> str:
        """
        Normalize '14TNL' or 'T14TNL' -> 'T14TNL'
        """
        tile = str(tile).strip().upper()
        if not tile:
            raise ValueError("Tile ID cannot be empty.")
        return tile if tile.startswith("T") else f"T{tile}"

    @staticmethod
    def split_tile(tile: str) -> dict:
        """
        Split 'T14TNL' into:
        zone='14', lat_band='T', grid1='N', grid2='L'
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
    
    @staticmethod
    def parse_filename(filename: str) -> dict:
        """
        Parse filenames like:
        HLS.S30.T14TNL.2025184T172110.v2.0.B04.tif
        HLS.L30.T14TNL.2025184T172110.v2.0.Fmask.tif
        """
        pattern = re.compile(
            r"^(HLS\.(S30|L30))\.(T[0-9]{2}[A-Z]{3})\."
            r"(\d{7}T\d{6})\.(v\d+\.\d+)\.([^.]+)\.([^.]+)$"
        )
        m = pattern.match(filename)
        if not m:
            return {
                "product_code": None,
                "product": None,
                "tile": None,
                "sensing_time_raw": None,
                "version_tag": None,
                "band": None,
                "ext": None,
            }

        product_code, product, tile, sensing_time_raw, version_tag, band, ext = m.groups()
        return {
            "product_code": product_code,   # HLS.S30 / HLS.L30
            "product": product,             # S30 / L30
            "tile": tile,                   # T14TNL
            "sensing_time_raw": sensing_time_raw,
            "version_tag": version_tag,     # v2.0
            "band": band,                   # B04 / Fmask / ...
            "ext": ext,                     # tif
        }

    @staticmethod
    def build_output_path(out_dir: str | Path,
        product: str, tile: str, time_start: str, filename: str) -> Path:
        """
        Build:
        {out_dir}/{product}/{year}/{zone}/{lat_band}/{grid1}/{grid2}/{filename}

        Example:
        out_dir/L30/2025/14/T/N/L/HLS.L30.T14TNL.2025184T172110.v2.0.B04.tif
        """
        out_dir = Path(out_dir)
        tile_parts = HlsDirUtil.split_tile(tile)
        year = pd.to_datetime(time_start).year

        return (
            out_dir
            / product
            / str(year)
            / tile_parts["zone"]
            / tile_parts["lat_band"]
            / tile_parts["grid1"]
            / tile_parts["grid2"]
            / filename
        )


class HlsImgUtil:

    @staticmethod
    def parse_granule(filepath):
        return re.search(HLS_IMG_REGEX, filepath).group(0)     # group 0 to match the full regex string

    @staticmethod
    def parse_sensor(filepath):
        return re.search(HLS_IMG_REGEX, filepath).group('sensor')

    @staticmethod
    def parse_tile(filepath):
        return re.search(HLS_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_year(filepath):
        return int(re.search(HLS_IMG_REGEX, filepath).group('year'))

    @staticmethod
    def parse_doy(filepath):
        return int(re.search(HLS_IMG_REGEX, filepath).group('doy'))

    @staticmethod
    def parse_band(filepath):
        return re.search(HLS_IMG_REGEX, filepath).group('band')

    @staticmethod
    def parse_month(filepath):
        year = HlsImgUtil.parse_year(filepath)
        doy = HlsImgUtil.parse_doy(filepath)
        month = TimeUtil.month_from_doy(year, doy)
        return month

    @staticmethod
    def list_by_year(infiles: List, year: int):
        res = []
        year_str = "%04d" % int(year)
        for filepath in infiles:
            matches = re.search(HLS_IMG_REGEX, filepath)
            parsed_year = matches.group('year')
            if year_str == parsed_year:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_month(infiles: List, year: int, month: int):
        res = []
        for filepath in infiles:
            parsed_year = HlsImgUtil.parse_year(filepath)
            parsed_month = HlsImgUtil.parse_month(filepath)
            if year == parsed_year and month == parsed_month:
                res.append(filepath)
        return res

    @staticmethod
    def list_by_comp_rule(infiles: List, rule: CompositeRule, nth: int):
        doy_range = comp_util.get_doy_range(rule, nth)
        res = []
        for filepath in infiles:
            doy = HlsImgUtil.parse_doy(filepath)
            if doy in doy_range:
                res.append(filepath)
        return res

    @staticmethod
    def _sort_key(filepath):
        m = re.search(HLS_IMG_REGEX, filepath)
        if m:
            return (int(m.group('year')), int(m.group('doy')), m.group('time'), m.group('sensor'), m.group('tile'))
        return (0, 0, "", "", os.path.basename(filepath))

    @staticmethod
    def list_by_comp_freq(infiles: List, freq: CompositeFrequency, year: int, nth: int):
        comp_rule = CompositeRule.get_rule(freq)
        if freq == CompositeFrequency.CF_1_Year:
            res = HlsImgUtil.list_by_year(infiles, year)
        elif freq == CompositeFrequency.CF_1_Month:
            res = HlsImgUtil.list_by_month(infiles, year, nth)
        elif freq in (CompositeFrequency.CF_3_Month,
                      CompositeFrequency.CF_2_Week,
                      CompositeFrequency.CF_15_Day,
                      CompositeFrequency.CF_10_Day,
                      CompositeFrequency.CF_1_Week,
                      CompositeFrequency.CF_1_Day):
            year_files = HlsImgUtil.list_by_year(infiles, year)
            res = HlsImgUtil.list_by_comp_rule(year_files, comp_rule, nth)
        else:
            raise ValueError(f"unsupported composite frequency: {freq}")
        return sorted(res, key=HlsImgUtil._sort_key)

    @staticmethod
    def get_filename_prefix(filename):
        parts = filename.split('_')
        prefix = "{0}_{1}".format(parts[0], parts[1])
        return prefix


class HlsCompImgUtil:
    """ HLS.C30.T21KWP.CF_1_Week.2021.17.Red.tif """
    @staticmethod
    def parse_tile(filepath):
        return re.search(HLS_COMP_IMG_REGEX, filepath).group('tile')

    @staticmethod
    def parse_band(filepath):
        return re.search(HLS_COMP_IMG_REGEX, filepath).group('band')

    @staticmethod
    def build_path(sensor="", year=None, tile=None):
        return HlsDirUtil.build_path(sensor, year, tile)

    @staticmethod
    def parse_comp_interval_suffix(filename):
        # HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
        parts = filename.split('.')
        tmp_suffix = parts[3:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix = ".".join(tmp_suffix)
        interval_str = ".".join(parts[4:6])  # year.interval -> 2019.04
        n = len(parts)
        tmp_parts = parts[3:n - 2]  # suffix -> CF_1_Month.10m.2019.04
        comp_interval_suffix = '.'.join(tmp_parts)
        return suffix, interval_str, comp_interval_suffix

    @staticmethod
    def parse_file_prefix_with_year(filename):
        # HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
        parts = filename.split('.')
        tmp_suffix = parts[:-3]  # suffix -> HLS.C30.T22KFV.CF_1_Week.2021
        return ".".join(tmp_suffix)


# ------------------------------------------------------- combined dir util to for different satellite
class DirUtil:

    def __init__(self, sat: Satellite):
        self.sat = sat
        self.util = None
        if self.sat == Satellite.S2:
            self.util = S2SafeDirUtil
        elif self.sat == Satellite.HLS:
            self.util = HlsDirUtil
        else:
            raise ValueError(f"unknown satellite: {sat}")

    def __repr__(self):
        return "%s, %s" % (self.sat, self.util)

    def __str__(self):
        return "%s, %s" % (self.sat, self.util)

    def list_by_comp_freq(self, infiles: List, freq: CompositeFrequency, year: int, nth: int):
        return self.util.list_by_comp_freq(infiles, freq, year, nth)


# ------------------------------------------------------- combined images util to for different satellite
class ImgUtil:

    def __init__(self, sat: Satellite):
        self.sat = sat
        self.util = None
        if self.sat == Satellite.S2:
            self.util = S2ImgUtil
        elif self.sat == Satellite.HLS:
            self.util = HlsImgUtil
        elif self.sat == Satellite.S1:
            self.util = None
        else:
            raise ValueError(f"unknown satellite: {sat}")

    def __repr__(self):
        return "%s, %s" % (self.sat, self.util)

    def __str__(self):
        return "%s, %s" % (self.sat, self.util)

    def list_by_comp_freq(self, infiles: List, freq: CompositeFrequency, year: int, nth: int):
        return self.util.list_by_comp_freq(infiles, freq, year, nth)

    def parse_granule(self, filepath):
        return self.util.parse_granule(filepath)

    def parse_sensor(self, filepath):
        return self.util.parse_sensor(filepath)

    def parse_doy(self, filepath):
        return self.util.parse_doy(filepath)

    def parse_tile(self, filepath):
        return self.util.parse_tile(filepath)

    def get_filename_prefix(self, filepath):
        return self.util.get_filename_prefix(filepath)


class CompImgUtil:

    def __init__(self, sat: Satellite):
        self.sat = sat
        self.util = None
        if self.sat == Satellite.S2:
            self.util = S2CompImgUtil
        elif self.sat == Satellite.HLS:
            self.util = HlsCompImgUtil
        else:
            raise ValueError(f"unknown satellite: {sat}")

    def __repr__(self):
        return "%s, %s" % (self.sat, self.util)

    def __str__(self):
        return "%s, %s" % (self.sat, self.util)

    def parse_tile(self, filepath):
        return self.util.parse_tile(filepath)

    def build_path(self, sensor, year, tile):
        return self.util.build_path(sensor, year, tile)

    def parse_comp_interval_suffix(self, filename):
        return self.util.parse_comp_interval_suffix(filename)

    def parse_file_prefix_with_year(self, filename):
        return self.util.parse_file_prefix_with_year(filename)

    def parse_band(self, filepath):
        return self.util.parse_band(filepath)

    @staticmethod
    def _gen_related_filepaths(basedir, basename, suffix, with_individual_meta=False, with_qa=False):
        # suffix = key  # CF_1_Month.10m.2019.04.B02.tif
        parts = suffix.split(".")
        # TMP_CODE
        # if "20m" in parts:
        #     out_bandname = parts[-3] + ".20m"
        # else:
        #     out_bandname = parts[-2]
        out_bandname = parts[-2]

        # TMP_CODE
        # if "20m" in parts:
        #     meta_suffix = '.'.join(parts[:-3])
        # else:
        #    meta_suffix = '.'.join(parts[:-2])
        meta_suffix = '.'.join(parts[:-2])

        # meta_suffix = '.'.join(parts[:-2])  # meta suffix -> CF_1_Month.10m.2019.04
        # HLS.C30.S23W059.CF_1_Week.2021.16.Nnir.tif
        # basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}"
        # meta_suffix: CF_1_Month.10m.2019.04, or CF_1_Week.2021.02
        outfile = f"{basedir}/{basename}.{suffix}"
        if with_individual_meta:
            meta_idx = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_DOY}-{out_bandname}.tif"
            meta_qa = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_QA}-{out_bandname}.tif"
            meta_granule = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_IDX}.tif"
            meta_doy = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_DOY}.tif"
            meta_qa = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_QA}.tif"
            meta_granule = f"{basedir}/{basename}.{meta_suffix}.{const.STR_META_GRANULE_LIST}.csv"
        if with_qa:
            return outfile, meta_idx, meta_doy, meta_granule, meta_qa
        else:
            return outfile, meta_idx, meta_doy, meta_granule


class DegCompImgUtil:

    def __init__(self, sat: Satellite):
        self.sat = sat
        self.util = None
        if self.sat == Satellite.S2:
            self.util = S2DegCompImgUtil
        elif self.sat == Satellite.HLS:
            self.util = HlsDegCompImgUtil
        else:
            raise ValueError(f"unknown satellite: {sat}")

    def __repr__(self):
        return "%s, %s" % (self.sat, self.util)

    def __str__(self):
        return "%s, %s" % (self.sat, self.util)

    def parse_tile(self, filepath):
        return self.util.parse_tile(filepath)
