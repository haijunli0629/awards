#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.composite.s2.basic import mpi_nth_max

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


if __name__ == '__main__':
    """ second max composite """
    try:
        begin_time = datetime.now()
        logger.info("mpi_2nd_max starting...")

        mpi_nth_max.do(nth_max=2)

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_2nd_max done, running_time: %s" % running_time)
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
