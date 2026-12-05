#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/11/29, 13:01:19
#
#


import logging

import numpy as np
from rios import applier

from awards.common import const
from awards.s2.brdf import brdf_correct, c_factor
from awards.s2.brdf.c_factor import ANGLE_SCALE, SR_SCALE
from awards.util import file_util

logger = logging.getLogger(__name__)


def _cal_average(info, inputs, outputs):
    """
    Called from RIOS. Average the input files.
    Assumes first image contains the totals for the input images.
    """
    tot = inputs.imgs[0].astype(np.float64)
    for img in inputs.imgs[1:]:
        tot = tot + img
    avg = tot / len(inputs.imgs)
    outputs.avg = np.rint(avg).astype(inputs.imgs[0].dtype)


def average(input_files, output_file, x_window_size=None, y_window_size=None):
    infiles = applier.FilenameAssociations()
    # names of input images from command line
    infiles.imgs = input_files

    outfiles = applier.FilenameAssociations()
    # Last name given on the command line is the output
    outfiles.avg = output_file

    controls = applier.ApplierControls()
    controls.setReferenceImage(infiles.imgs[0])
    if x_window_size is not None:
        controls.setWindowXsize(x_window_size)
    if y_window_size is not None:
        controls.setWindowYsize(y_window_size)
    controls.setCalcStats(False)
    controls.setOutputDriverName('GTiff')
    controls.setCreationOptions(["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"])
    # controls.setNumThreads(10)
    # controls.setJobManagerType("mpi")
    applier.apply(_cal_average, infiles, outfiles, controls=controls)
    

def _cal_average_azimuth(info, inputs, outputs):
    """
    Called from RIOS. Circularly average azimuth angles (scaled by ANGLE_SCALE) using (sin, cos) -> atan2.
    """
    sin_tot = np.zeros_like(inputs.imgs[0], dtype=np.float64)
    cos_tot = np.zeros_like(inputs.imgs[0], dtype=np.float64)
    for img in inputs.imgs:
        rad = np.deg2rad(img.astype(np.float64) / ANGLE_SCALE)
        sin_tot += np.sin(rad)
        cos_tot += np.cos(rad)
    avg_deg = np.rad2deg(np.arctan2(sin_tot, cos_tot)) % 360.0
    outputs.avg = np.rint(avg_deg * ANGLE_SCALE).astype(inputs.imgs[0].dtype)


def average_azimuth(input_files, output_file, x_window_size=None, y_window_size=None):
    infiles = applier.FilenameAssociations()
    infiles.imgs = input_files

    outfiles = applier.FilenameAssociations()
    outfiles.avg = output_file

    controls = applier.ApplierControls()
    controls.setReferenceImage(infiles.imgs[0])
    if x_window_size is not None:
        controls.setWindowXsize(x_window_size)
    if y_window_size is not None:
        controls.setWindowYsize(y_window_size)
    controls.setCalcStats(False)
    controls.setOutputDriverName('GTiff')
    controls.setCreationOptions(["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"])
    applier.apply(_cal_average_azimuth, infiles, outfiles, controls=controls)


def _cal_nbar(info, inputs, outputs, other_args):
    """
    Called from RIOS. calculate NBAR via BRDF correction
    """
    band = other_args.band
    nodata = other_args.nodata

    arr_in_int = inputs.infile[0].astype(np.int32)
    arr_mask = (arr_in_int != nodata).astype(np.uint8)
    arr_in = arr_in_int / SR_SCALE
    arr_sza = inputs.sza_file[0] / ANGLE_SCALE
    arr_saa = inputs.saa_file[0] / ANGLE_SCALE
    arr_vza = inputs.vza_file[0] / ANGLE_SCALE
    arr_vaa = inputs.vaa_file[0] / ANGLE_SCALE
    brdf_param = c_factor.BRDF_PARAMS[band]

    arr_nbar = brdf_correct.core_calculation(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                                             nodata=const.Int16_NoData)
    # RIOS expects 3D (nbands, rows, cols)
    outputs.nbar = np.expand_dims(arr_nbar, axis=0)


def nbar(infile, band, sza_file, saa_file, vza_file, vaa_file,
         outfile, nodata=const.Zero,
         x_window_size=None, y_window_size=None, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    file_util.mkdir_for_file(outfile)

    infiles = applier.FilenameAssociations()
    # names of input images from command line
    infiles.infile = infile
    infiles.sza_file = sza_file
    infiles.saa_file = saa_file
    infiles.vza_file = vza_file
    infiles.vaa_file = vaa_file

    outfiles = applier.FilenameAssociations()
    # Last name given on the command line is the output
    outfiles.nbar = outfile

    other_args = applier.OtherInputs()
    other_args.band = band
    other_args.nodata = nodata

    controls = applier.ApplierControls()
    controls.setReferenceImage(infiles.infile)
    if x_window_size is not None:
        controls.setWindowXsize(x_window_size)
    if y_window_size is not None:
        controls.setWindowYsize(y_window_size)
    controls.setCalcStats(False)
    controls.setOutputDriverName('GTiff')
    controls.setCreationOptions(["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"])
    # controls.setNumThreads(10)
    # controls.setJobManagerType("mpi")
    applier.apply(_cal_nbar, infiles, outfiles, otherArgs=other_args, controls=controls)
