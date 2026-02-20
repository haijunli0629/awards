#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

class S2Image:

    def __init__(self, product_id, mgrs_tile, sensing_time, base_url, total_size, cloud_cover):
        self.product_id = product_id
        self.mgrs_tile = mgrs_tile
        self.sensing_time = sensing_time
        self.base_url = base_url
        self.total_size = total_size
        self.cloud_cover = cloud_cover

    def __repr__(self):
        return "S2Image(product_id=%s, mgrs_tile=%s, sensing_time=%s, base_url=%s, " \
               "total_size=%s, cloud_cover=%s )" % (
                   self.product_id, self.mgrs_tile, self.sensing_time,
                   self.base_url, self.total_size, self.cloud_cover)

    def __str__(self):
        return "S2Image(product_id=%s, mgrs_tile=%s, sensing_time=%s, base_url=%s, " \
               "total_size=%s, cloud_cover=%s )" % (
                   self.product_id, self.mgrs_tile, self.sensing_time,
                   self.base_url, self.total_size, self.cloud_cover)
