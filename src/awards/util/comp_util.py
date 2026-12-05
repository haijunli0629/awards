#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/14, 10:17
#
#


import datetime
import logging

from awards.common import const
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval, CompositeRule

logger = logging.getLogger(__name__)


def get_composite_frequency_by_str(freq_str):
    comp_freq = FREQUENCY_DICT.get(freq_str)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (freq_str, const.COMPOSITE_FREQUENCY_USAGE))
    return comp_freq


def get_composite_range(composite: Composite, nth_of_frequencies):
    comp_cnt = composite.rule.cnt
    comp_range = range(1, comp_cnt + 1)
    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num > comp_cnt or num <= 0:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "and greater than 0 when using composite rule [%s]" %
                                 (num, nth_of_frequencies, comp_cnt, composite.rule))
        comp_range = nth_of_frequencies
        logger.debug("only composite for nth_of_frequencies: %s" % nth_of_frequencies)
    return comp_range


def get_doy_range(rule: CompositeRule, nth):
    interval = rule.interval
    cnt = rule.cnt
    if not (0 < nth <= cnt):
        raise ValueError(f"nth should be in the range [1, {cnt}]: {nth}")

    start_doy = interval * (nth - 1) + 1
    end_doy = start_doy + interval
    # for CF_2_Week, CF_15_Day, CF_10_Day, CF_1_Week we merge the last two intervals
    if nth == cnt:
        end_doy = 367
    return range(start_doy, end_doy)


def get_comp_intervals(start_intv: CompositeInterval, end_intv: CompositeInterval):
    start_freq = start_intv.comp_freq.name
    end_freq = end_intv.comp_freq.name
    if start_freq != end_freq:
        raise ValueError(f"start_freq ({start_freq}) != end_freq ({end_freq})")

    res = []
    start_year = start_intv.year
    start_nth = start_intv.nth
    end_year = end_intv.year
    end_nth = end_intv.nth
    composite = Composite(start_intv.comp_freq)
    comp_cnt = composite.rule.cnt
    comp_freq = start_intv.comp_freq
    if start_year == end_year:
        if start_nth > end_nth:
            raise ValueError(f"within a single year ({start_year}), the start_nth ({start_nth}) "
                             f"should less or equal than end_nth ({end_nth})")
        for nth in range(start_nth, end_nth + 1):
            candidate_comp_intv = CompositeInterval(start_year, nth, comp_freq)
            res.append(candidate_comp_intv)
    elif start_year > end_year:
        raise ValueError(f"start_year ({start_year}) must be <= end_year ({end_year})")
    else:
        for year in range(start_year, end_year + 1):
            if year == start_year:
                for nth in range(start_nth, comp_cnt + 1):
                    candidate_comp_intv = CompositeInterval(year, nth, comp_freq)
                    res.append(candidate_comp_intv)
            elif year == end_year:
                for nth in range(1, end_nth + 1):
                    candidate_comp_intv = CompositeInterval(year, nth, comp_freq)
                    res.append(candidate_comp_intv)
            else:
                for nth in range(1, comp_cnt + 1):
                    candidate_comp_intv = CompositeInterval(year, nth, comp_freq)
                    res.append(candidate_comp_intv)
    return sorted(res)


def get_candi_comp_intv_for_gap_fill(tgt_comp_intv: CompositeInterval):
    composite = Composite(tgt_comp_intv.comp_freq)
    comp_cnt = composite.rule.cnt
    gap_fill_interval = composite.rule.gap_fill_interval
    comp_freq = composite.freq

    tgt_year = tgt_comp_intv.year
    tgt_nth = tgt_comp_intv.nth
    all_nths = range(1, comp_cnt + 1)

    res = []
    for i in range(tgt_nth - gap_fill_interval, tgt_nth + gap_fill_interval + 1):
        if i < 1:
            # previous year
            candidate_year = tgt_year - 1
            candidate_nth = all_nths[i - 1]
        elif i > comp_cnt:
            # next year
            candidate_year = tgt_year + 1
            candidate_nth = all_nths[i - comp_cnt - 1]
        else:
            # current year
            candidate_year = tgt_year
            candidate_nth = i
        candidate_comp_intv = CompositeInterval(candidate_year, candidate_nth, comp_freq)
        res.append(candidate_comp_intv)  # all candidates including pre/cur/nxt

    res = sorted(res)
    res_pre = res[0: gap_fill_interval]
    n = len(res)
    res_nxt = res[gap_fill_interval + 1: n]
    return res, res_pre, res_nxt


def day_of_year_to_date(year, day_of_year, date_fmt='%Y%m%d'):
    # Create a date object for the first day of the given year
    first_day_of_year = datetime.date(year, 1, 1)

    # Calculate the date by adding the day_of_year - 1 days to the first day
    target_date = first_day_of_year + datetime.timedelta(days=day_of_year - 1)

    # Format the date as yyyy/mm/dd
    formatted_date = target_date.strftime(date_fmt)

    return formatted_date

