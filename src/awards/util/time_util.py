#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import calendar
import math
from datetime import datetime

from dateutil import parser


class TimeUtil:

    @staticmethod
    def date_to_day_of_year(year, month, day):
        datetime = parser.parse("%s %s %s" % (year, month, day))
        day_of_year = datetime.timetuple().tm_yday
        return day_of_year

    @staticmethod
    def nth_of_interval(day_of_year, interval):
        res = float(day_of_year) / float(interval)
        return math.ceil(res)

    @staticmethod
    def month_from_doy(year, doy):
        d = datetime.strptime('{} {}'.format(doy, year), '%j %Y')
        return d.month

    @staticmethod
    def days_of_year(year):
        leap = calendar.isleap(year)
        if leap:
            return 366
        else:
            return 365
