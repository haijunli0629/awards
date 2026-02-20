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
    outputs.avg = avg.astype(img.dtype)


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
