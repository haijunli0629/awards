#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/09/19 20:51
#
#


import logging

logger = logging.getLogger(__name__)


def get_bit_at_idx(num, idx):
    """ get the bit 0/1 at the index of a number, the index starts from 0, from right to left """
    mask = 1 << idx
    masked_num = num & mask
    bit = masked_num >> idx
    return bit


def is_odd(num):
    if num & 1 == 1:
        return True
    else:
        return False


def is_odd_bit_at_idx(num, idx):
    bit = get_bit_at_idx(num, idx)
    return is_odd(bit)


