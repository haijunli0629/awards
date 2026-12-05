#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import hashlib
import itertools
import logging

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const, gdal_func
from awards.common.img import ImgSpace
from awards.util import file_util

# from mpi4py.util import pkl5
logger = logging.getLogger(__name__)

COMM = pkl5.Intracomm(MPI.COMM_WORLD)
RANK = COMM.Get_rank()
RANK_SIZE = COMM.Get_size()
PNAME = MPI.Get_processor_name()
ROOT = 0


class BatchIdx2D:
    def __init__(self, idx, n_batch_width, n_batch_height, row_idx, col_idx):
        self.idx = idx
        self.n_batch_width = n_batch_width
        self.n_batch_height = n_batch_height
        self.row_idx = row_idx
        self.col_idx = col_idx
        return

    def __repr__(self):
        return str(self.idx)

    def __str__(self):
        return str(self.idx)

    def to_string(self):
        return "BatchIdx2D(idx=%s, n_batch_width=%s, n_batch_height=%s, row_idx=%s, col_idx=%s)" % \
               (self.idx, self.n_batch_width, self.n_batch_height, self.row_idx, self.col_idx)


def cal_batch_idx_in_rank(n_batch, rank_size, rank, with_round_robin=False):
    if rank_size > n_batch:
        logger.warning("mpi np rank_size (%s) is larger than n_batch (%s); excess ranks will idle" %
                       (rank_size, n_batch))
    if with_round_robin:
        logger.debug("cal_batch_idx_in_rank with_round_robin")
        dict_rank = {}
        for i in np.arange(0, rank_size, 1):
            dict_rank[i] = []

        counter = 0
        for i in np.arange(0, n_batch, 1):
            for j in np.arange(0, rank_size, 1):
                idx = i + counter
                if idx >= n_batch:
                    break
                dict_rank[j].append(idx)
                counter += 1
            counter -= 1
        batch_idx_in_rank = np.array(dict_rank[rank], dtype=int)
    else:
        # share task evenly accross process
        # https://stackoverflow.com/questions/15658145/how-to-share-work-roughly-evenly-between-processes-in-mpi-despite-the-array-size
        count = int(n_batch / rank_size)
        remainder = n_batch % rank_size
        if rank < remainder:
            # The first 'remainder' ranks get 'count + 1' tasks each
            start = rank * (count + 1)
            stop = start + count
        else:
            # The remaining 'size - remainder' ranks get 'count' task each
            start = rank * count + remainder
            stop = start + (count - 1)

        # we have to ensure that the idx list in each rank is incremental, if np.concatenate is used to merge
        # for example, prediction/read/write images
        batch_idx_in_rank = np.arange(start=start, stop=stop + 1, step=1, dtype=int)

    # batch_idx_in_rank = batch_idx_in_rank.tolist()
    cur_cnt = len(batch_idx_in_rank)
    logger.info("rank: %s, n_batch: %s, cur_cnt: %s, batch_idx_in_rank: %s, with_round_robin: %s" %
                (rank, n_batch, cur_cnt, batch_idx_in_rank, with_round_robin))
    return batch_idx_in_rank


def   cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank):
    """ calculate 2-d batch index in rank """
    if n_batch != n_batch_height * n_batch_width:
        raise ValueError(
            "n_batch (%s) != n_batch_height (%s) * n_batch_width (%s)" % (n_batch, n_batch_height, n_batch_width))
    if rank_size > n_batch:
        logger.warning("mpi np rank_size (%s) is larger than n_batch (%s); excess ranks will idle" %
                       (rank_size, n_batch))

    # share task evenly accross process
    # https://stackoverflow.com/questions/15658145/how-to-share-work-roughly-evenly-between-processes-in-mpi-despite-the-array-size
    count = int(n_batch / rank_size)
    remainder = n_batch % rank_size
    if rank < remainder:
        # The first 'remainder' ranks get 'count + 1' tasks each
        start = rank * (count + 1)
        stop = start + count
    else:
        # The remaining 'size - remainder' ranks get 'count' task each
        start = rank * count + remainder
        stop = start + (count - 1)

    # -- we have to ensure that the idx list in each rank is incremental, because np.concatenate is used to merge
    # list results of multiple idx
    batch_idx_in_rank = np.arange(start=start, stop=stop + 1, step=1, dtype=int)
    # batch_idx_in_rank = batch_idx_in_rank.tolist()
    cur_cnt = len(batch_idx_in_rank)
    logger.info("rank: %s, n_batch: %s, cur_cnt: %s, batch_idx_in_rank: %s" %
                (rank, n_batch, cur_cnt, batch_idx_in_rank))
    # calculate 2-d index according to the idx
    batch_idx_2d_in_rank = []
    for idx in batch_idx_in_rank:
        row_idx = int(idx / n_batch_width)
        col_idx = idx - n_batch_width * row_idx
        idx2d = BatchIdx2D(idx, n_batch_width, n_batch_height, row_idx, col_idx)
        batch_idx_2d_in_rank.append(idx2d)
    return batch_idx_2d_in_rank


def cal_sub_arr_in_rank(n_batch, rank_size, rank, arr):
    idx = cal_batch_idx_in_rank(n_batch, rank_size, rank)
    return np.asarray(arr)[idx]


def gather_and_touch(send_obj, root, outdir, suffix):
    recv_obj = COMM.gather(send_obj, root=root)
    if RANK == root:
        logger.info("rank %s, sum up gathered statistics" % RANK)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple = []
        for a_tup in recv_obj:
            tuple.append(a_tup)
            count += 1

        if count != RANK_SIZE:
            logger.error("count (%s) != rank_size (%s)" % (count, RANK_SIZE))

        # sort by rank
        tuple.sort(key=lambda tup: tup[0])
        success = True
        for ele in tuple:
            the_rank = ele[0]
            success_in_rank = ele[1]
            if not success_in_rank:
                logger.error("the_rank (%s/%s) failed" % (the_rank, RANK_SIZE))
            success &= success_in_rank

        if success:
            file_util.touch_newest_flag(outdir, suffix)


def send_recv_img(infile, img_width, img_height,
                  batch_size_in_height, batch_size_in_width,
                  n_batch, n_batch_height, n_batch_width, rank_cnt):
    width = img_width
    height = img_height
    cur_data_dict = {}
    exp = False
    exp_msg = None
    arr2d = None
    if RANK == ROOT:
        logger.info(f"rank {RANK}/{RANK_SIZE}, send_recv_img, read file: {infile}")
        try:
            arr2d = gdal_func.readFile2Arr(infile)
            if arr2d is None:
                raise ValueError(f"failed to read image: {infile}")
        except Exception as e:
            logger.exception(e)
            exp = True
            exp_msg = e
    exp = COMM.bcast(exp, root=ROOT)
    exp_msg = COMM.bcast(exp_msg, root=ROOT)
    if exp:
        raise exp_msg

    if RANK == ROOT:
        for i in range(0, rank_cnt):
            data_dict = {}
            tmp_batch_idx_in_rank = cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_cnt, i)
            logger.debug(f"rank {RANK}/{RANK_SIZE}, cal in rank {i}, tmp_batch_idx_in_rank: {tmp_batch_idx_in_rank}")
            for idx in tmp_batch_idx_in_rank:
                xoff = int(batch_size_in_width * idx.col_idx)
                yoff = int(batch_size_in_height * idx.row_idx)
                xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
                ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
                data = arr2d[yoff:yoff + ysize, xoff:xoff + xsize]
                data_dict[idx.idx] = data
            if i == ROOT:
                cur_data_dict = data_dict
                continue
            else:
                logger.debug(f"rank {RANK}/{RANK_SIZE}, send data_dict to rank {i}")
                req = COMM.isend(data_dict, dest=i, tag=i)  # nonblocking send
                req.wait()
    else:
        logger.info(f"rank {RANK}/{RANK_SIZE}, recv, infile: {infile}")
        cur_data_dict = COMM.recv(source=ROOT, tag=RANK)  # blocking recv
    return cur_data_dict


def send_recv_img_space_x_arr(img_space: ImgSpace, img_width, img_height,
                              batch_size_in_height, batch_size_in_width,
                              n_batch, n_batch_height, n_batch_width, rank_cnt,
                              with_invalid=False, check_dtype=True, tag_str="", as_dtype=True):
    """ return a dict, the key is the batch idx.idx, the value is a df for this batch idx,
    the file ids are the columns of the df"""
    width = img_width
    height = img_height
    cur_df_dict = {}
    add_tag = gen_int_from_text(tag_str)

    x_arr = None
    x_ids = None
    if RANK == ROOT:
        logger.info(f"rank {RANK}/{RANK_SIZE}, send_recv_img_space_x_arr, read img_space...")
        exp = False
        exp_msg = None
        try:
            x_arr, x_ids = img_space.read_as_x_arr(with_invalid=with_invalid, check_dtype=check_dtype, as_dtype=as_dtype)
        except Exception as e:
            logger.error("broadcast exception to all processes...")
            logger.exception(e)
            exp = True
            exp_msg = e
    else:
        exp = None
        exp_msg = None
    exp = COMM.bcast(exp, root=ROOT)  # broadcast exception to all processes
    exp_msg = COMM.bcast(exp_msg, root=ROOT)  # broadcast exception to all processes

    if exp:
        raise exp_msg

    if RANK == ROOT:
        # logger.info(f"rank {RANK}/{RANK_SIZE}, send_recv_img_space_x_arr, read img_space...")
        # x_arr, x_ids = img_space.read_as_x_arr(with_invalid=with_invalid, check_dtype=check_dtype, as_dtype=as_dtype)

        for i in range(0, rank_cnt):
            df_dict = {}
            tmp_batch_idx_in_rank = cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_cnt, i)
            logger.debug(f"rank {RANK}/{RANK_SIZE}, cal in rank {i}, tmp_batch_idx_in_rank: {tmp_batch_idx_in_rank}")
            for idx in tmp_batch_idx_in_rank:
                xoff = int(batch_size_in_width * idx.col_idx)
                yoff = int(batch_size_in_height * idx.row_idx)
                xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
                ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
                cur_x_arr = x_arr[:, yoff:yoff + ysize, xoff:xoff + xsize]

                logger.debug(f"rank {RANK}/{RANK_SIZE}, cal in rank {i}, build df from the x_arr for idx: {idx}, "
                             f"cur_x_arr shape: {cur_x_arr.shape}")
                # convert current 3d array as 2d, then generate a df from the 2d array
                cnt_arr_2d, j, k = cur_x_arr.shape
                res_arr_2d = cur_x_arr.flatten().reshape((cnt_arr_2d, j * k)).T
                df = pd.DataFrame(data=res_arr_2d, columns=x_ids)  # the file ids in ImgSpace are the columns
                df_dict[idx.idx] = df
            if i == ROOT:
                cur_df_dict = df_dict
                continue
            else:
                logger.debug(f"rank {RANK}/{RANK_SIZE}, send data_dict to rank {i}")
                # COMM.send(df_dict, dest=i)
                req = COMM.isend(df_dict, dest=i, tag=i + add_tag)  # nonblocking send
                req.wait()
    else:
        logger.debug(f"rank {RANK}/{RANK_SIZE}, add_tag: {add_tag}, recv waiting...")
        cur_df_dict = COMM.recv(source=ROOT, tag=RANK + add_tag)  # blocking recv
        # req = COMM.irecv(source=ROOT, tag=RANK + add_tag)  # non-blocking recv
        # req.wait()
        logger.debug(f"rank {RANK}/{RANK_SIZE}, recv done...")
    return cur_df_dict


def extract_tuple_by_doy(data, doy, with_sort=False):
    """
    Sort by rank, filter by given DOY, then sort by idx.idx.
    Returns xoff_list, yoff_list, arr2d_list
    """
    # Step 1: Sort outer list by rank
    sorted_data = sorted(data, key=lambda x: x[0])

    # Step 2: Collect matching tuples for the given DOY
    filtered = []
    for _, tuple_list in sorted_data:
        for tup in tuple_list:
            doy_val, idx, xoff, yoff, arr2d = tup
            if int(doy_val) == int(doy):  # safe comparison
                filtered.append((idx, xoff, yoff, arr2d))

    if not filtered:
        logger.error(f"No entries found for DOY {doy}")
        # return [], [], []

    # Step 3: Sort by idx
    filtered_sorted = sorted(filtered, key=lambda x: x[0])

    # Step 4: Extract outputs
    xoff_list = [x[1] for x in filtered_sorted]
    yoff_list = [x[2] for x in filtered_sorted]
    arr2d_list = [x[3] for x in filtered_sorted]

    return xoff_list, yoff_list, arr2d_list


def gather_and_write_with_doys(send_obj, root, tile, outdir, doys, height, width, geos, proj, gdal_dtype=None,
                     nodata=const.Zero, with_block=False):
    recv_obj = COMM.gather(send_obj, root=root)
    if RANK == root:
        logger.debug("rank %s, gather_and_write" % RANK)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        data = []
        for a_tup in recv_obj:
            data.append(a_tup)
            count += 1

        if count != RANK_SIZE:
            logger.error("count (%s) != n_chunks (%s)" % (count, RANK_SIZE))
        # sort by rank, tuple_list of (rank, (doy, idx.idx, xoff, yoff, tmp_pred_2d))
        # Step 1: Sort by rank
        sorted_data = sorted(data, key=lambda x: x[0])

        for doy in doys:
            xoff_list, yoff_list, arr2d_list = extract_tuple_by_doy(sorted_data, doy)
            cur_outdir = f"{outdir}/{doy}"
            file_util.mkdir(cur_outdir)
            out_tif = f"{cur_outdir}/{tile}.pred.doy.{doy}.tif"

            file_util.mkdir_for_file(out_tif)
            if with_block:
                logger.info(f"rank {RANK}, writeArr2TifInBlock: {out_tif}")
                gdal_func.writeArr2TifInBlock(outfile=out_tif, bandIndex=1, noData=nodata,
                                              gdalDataType=gdal_dtype, geoTrans=geos, proj=proj, width=width, height=height,
                                              xoffs=xoff_list, yoffs=yoff_list, arr2ds=arr2d_list)
            else:
                # reconstruct the final 2d array from all block, then only write once instead of blocks to reduce IO
                cnt_batch = len(xoff_list)
                if len(yoff_list) != cnt_batch or len(arr2d_list) != cnt_batch:
                    raise ValueError("length of xoffs (%s) and yoffs (%s) and arr2ds (%s) are not equal" %
                                     (len(xoff_list), len(yoff_list), len(arr2d_list)))

                arr2d_all = np.full(shape=(height, width), fill_value=(0 if nodata is None else nodata),
                                    dtype=(arr2d_list[0].dtype if cnt_batch > 0 else np.float64))
                for i in range(cnt_batch):
                    xoff = xoff_list[i]
                    yoff = yoff_list[i]
                    arr2d = arr2d_list[i]
                    ysize, xsize = arr2d.shape
                    arr2d_all[yoff:yoff + ysize, xoff:xoff + xsize] = arr2d

                logger.info(f"rank {RANK}, cnt_batch: {cnt_batch}, writeArr2Tif: {out_tif}")
                gdal_func.writeArr2Tif(out_tif, arr2d_all, bandIndex=1, noData=nodata, gdal_dtype=gdal_dtype,
                                       geos=geos, proj=proj)


def gather_and_write(send_obj, root, out_tif, height, width, geos, proj, gdal_dtype=None,
                     nodata=const.Zero, with_block=False):
    recv_obj = COMM.gather(send_obj, root=root)
    if RANK == root:
        logger.debug("rank %s, gather_and_write" % RANK)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple_list = []
        for a_tup in recv_obj:
            tuple_list.append(a_tup)
            count += 1

        if count != RANK_SIZE:
            logger.error("count (%s) != n_chunks (%s)" % (count, RANK_SIZE))
        # sort by rank, tuple_list of (rank, (idx, xoff, yoff, arr2d))
        tuple_list.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple_list]
        # real tuple list is (idx, xoff, yoff, arr2d), then this is a list of tuple list
        a_list_of_tup_list = [i[1] for i in tuple_list]
        logger.debug("com_rank_list: %s" % rank_list)
        list_of_tup_list = list(itertools.chain.from_iterable(a_list_of_tup_list))
        # sort by idx for real tuple list
        list_of_tup_list.sort(key=lambda tup: tup[0])
        idx_list = [i[0] for i in list_of_tup_list]
        xoff_list = [i[1] for i in list_of_tup_list]
        yoff_list = [i[2] for i in list_of_tup_list]
        arr2d_list = [i[3] for i in list_of_tup_list]

        file_util.mkdir_for_file(out_tif)
        if with_block:
            logger.info(f"rank {RANK}, writeArr2TifInBlock: {out_tif}")
            gdal_func.writeArr2TifInBlock(outfile=out_tif, bandIndex=1, noData=nodata,
                                          gdalDataType=gdal_dtype, geoTrans=geos, proj=proj, width=width, height=height,
                                          xoffs=xoff_list, yoffs=yoff_list, arr2ds=arr2d_list)

        else:
            # reconstruct the final 2d array from all block, then only write once instead of blocks to reduce IO
            cnt_batch = len(xoff_list)
            if len(yoff_list) != cnt_batch or len(arr2d_list) != cnt_batch:
                raise ValueError("length of xoffs (%s) and yoffs (%s) and arr2ds (%s) are not equal" %
                                 (len(xoff_list), len(yoff_list), len(arr2d_list)))

            arr2d_all = np.full(shape=(height, width), fill_value=(0 if nodata is None else nodata),
                                dtype=(arr2d_list[0].dtype if cnt_batch > 0 else np.float64))
            for i in range(cnt_batch):
                xoff = xoff_list[i]
                yoff = yoff_list[i]
                arr2d = arr2d_list[i]
                ysize, xsize = arr2d.shape
                arr2d_all[yoff:yoff + ysize, xoff:xoff + xsize] = arr2d

            logger.info(f"rank {RANK}, cnt_batch: {cnt_batch}, writeArr2Tif: {out_tif}")
            gdal_func.writeArr2Tif(out_tif, arr2d_all, bandIndex=1, noData=nodata, gdal_dtype=gdal_dtype,
                                   geos=geos, proj=proj)


def write_tup_list_to_tif(tup_list, out_tif, height, width, geos, proj, gdal_dtype=None, nodata=const.Zero):
    # real tuple list is (idx, xoff, yoff, arr2d), then this is a list of tuple list
    # sort by idx for real tuple list
    tup_list.sort(key=lambda tup: tup[0])
    # idx_list = [i[0] for i in tup_list]
    xoff_list = [i[1] for i in tup_list]
    yoff_list = [i[2] for i in tup_list]
    arr2d_list = [i[3] for i in tup_list]

    file_util.mkdir_for_file(out_tif)
    # reconstruct the final 2d array from all block, then only write once instead of blocks to reduce IO
    cnt_batch = len(xoff_list)
    if len(yoff_list) != cnt_batch or len(arr2d_list) != cnt_batch:
        raise ValueError("length of xoffs (%s) and yoffs (%s) and arr2ds (%s) are not equal" %
                         (len(xoff_list), len(yoff_list), len(arr2d_list)))

    arr2d_all = np.full(shape=(height, width), fill_value=(0 if nodata is None else nodata),
                        dtype=(arr2d_list[0].dtype if cnt_batch > 0 else np.float64))
    for i in range(cnt_batch):
        xoff = xoff_list[i]
        yoff = yoff_list[i]
        arr2d = arr2d_list[i]
        ysize, xsize = arr2d.shape
        arr2d_all[yoff:yoff + ysize, xoff:xoff + xsize] = arr2d

    logger.info(f"cnt_batch: {cnt_batch}, writeArr2Tif: {out_tif}")
    gdal_func.writeArr2Tif(out_tif, arr2d_all, bandIndex=1, noData=nodata, gdal_dtype=gdal_dtype, geos=geos, proj=proj)


def gen_int_from_text(text: str):
    """Return a deterministic non-negative MPI tag offset strictly safe under MPI's guaranteed TAG_UB >= 32767."""
    m = hashlib.md5()
    m.update(text.encode('utf-8'))
    # Keep offset in [0, 16383] so `rank + add_tag` never exceeds MPI_TAG_UB
    # (OpenMPI+UCX caps TAG_UB at 2^23 - 1 = 8,388,607; the previous 7-digit decimal
    # prefix up to 9,999,999 crashed with MPI_ERR_TAG on strings like "mpi_deg_tiling_comp.ValidObs").
    return int(m.hexdigest()[:8], 16) % 16384
