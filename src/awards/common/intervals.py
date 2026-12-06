from __future__ import annotations

import datetime
from enum import Enum
from functools import total_ordering

from awards.common import const


class CompositeFrequency(Enum):
    CF_1_Year = "CF_1_Year"
    CF_1_Month = "CF_1_Month"
    CF_2_Week = "CF_2_Week"
    CF_15_Day = "CF_15_Day"
    CF_10_Day = "CF_10_Day"
    CF_1_Day = "CF_1_Day"
    CF_1_Week = "CF_1_Week"
    CF_3_Month = "CF_3_Month"


class CompositeRule:
    def __init__(self, freq: CompositeFrequency, interval: int, cnt: int, gap_fill_interval: int):
        self.freq = freq
        self.name = self.freq.name
        self.interval = interval
        self.cnt = cnt
        self.gap_fill_interval = gap_fill_interval

    def __repr__(self) -> str:
        return (
            f"CompositeRule(frequency: {self.freq.name}, name: {self.name}, "
            f"interval: {self.interval}, cnt: {self.cnt})"
        )

    def __str__(self) -> str:
        return repr(self)

    @staticmethod
    def get_rule(freq: CompositeFrequency) -> CompositeRule:
        return RULE_DICT[freq]


RULE_DICT: dict[CompositeFrequency, CompositeRule] = {
    CompositeFrequency.CF_1_Year: CompositeRule(CompositeFrequency.CF_1_Year, 365, 1, 1),
    CompositeFrequency.CF_1_Month: CompositeRule(CompositeFrequency.CF_1_Month, 30, 12, 1),
    CompositeFrequency.CF_2_Week: CompositeRule(CompositeFrequency.CF_2_Week, 14, 26, 2),
    CompositeFrequency.CF_15_Day: CompositeRule(CompositeFrequency.CF_15_Day, 15, 24, 2),
    CompositeFrequency.CF_10_Day: CompositeRule(CompositeFrequency.CF_10_Day, 10, 36, 3),
    CompositeFrequency.CF_1_Day: CompositeRule(CompositeFrequency.CF_1_Day, 1, 366, 1),
    CompositeFrequency.CF_1_Week: CompositeRule(CompositeFrequency.CF_1_Week, 7, 52, 4),
    CompositeFrequency.CF_3_Month: CompositeRule(CompositeFrequency.CF_3_Month, 90, 4, 1),
}

FREQUENCY_DICT: dict[str, CompositeFrequency] = {
    "1y": CompositeFrequency.CF_1_Year,
    "1d": CompositeFrequency.CF_1_Day,
    "1m": CompositeFrequency.CF_1_Month,
    "2w": CompositeFrequency.CF_2_Week,
    "15d": CompositeFrequency.CF_15_Day,
    "10d": CompositeFrequency.CF_10_Day,
    "1w": CompositeFrequency.CF_1_Week,
    "3m": CompositeFrequency.CF_3_Month,
}


@total_ordering
class CompositeInterval:
    def __init__(self, year: int, nth: int, comp_freq: CompositeFrequency):
        self.year = year
        self.nth = nth
        self.comp_freq = comp_freq
        rule = CompositeRule.get_rule(comp_freq)
        if not (1 <= nth <= rule.cnt):
            raise ValueError(
                f"the nth ({nth}) should be in the range of [1, {rule.cnt}] in composite [{rule}]"
            )

    def __repr__(self) -> str:
        return f"CompositeInterval({self.year}, {self.nth}, {self.comp_freq.name})"

    def __str__(self) -> str:
        return repr(self)

    def to_string(self, seperator: str = ".") -> str:
        return f"{self.year}{seperator}{self.nth:02d}"

    def __eq__(self, other: object) -> bool:
        if not (hasattr(other, "year") and hasattr(other, "nth") and hasattr(other, "comp_freq")):
            return NotImplemented
        return (self.year, self.nth) == (other.year, other.nth)

    def __hash__(self) -> int:
        return hash((self.year, self.nth))

    def __lt__(self, other: object) -> bool:
        if not (hasattr(other, "year") and hasattr(other, "nth") and hasattr(other, "comp_freq")):
            return NotImplemented
        return (self.year, self.nth) < (other.year, other.nth)


def get_composite_frequency_by_str(freq_str: str) -> CompositeFrequency:
    """Resolve short frequency code (e.g. ``'1m'``, ``'10d'``) to ``CompositeFrequency``."""
    comp_freq = FREQUENCY_DICT.get(freq_str)
    if comp_freq is None:
        raise ValueError(f"unsupported frequency: {freq_str} \n {const.COMPOSITE_FREQUENCY_USAGE}")
    return comp_freq


def get_doy_range(rule: CompositeRule, nth: int) -> range:
    """Return half-open ``range(start_doy, end_doy)`` for period ``nth`` under ``rule``."""
    interval = rule.interval
    cnt = rule.cnt
    if not (0 < nth <= cnt):
        raise ValueError(f"nth should be in the range [1, {cnt}]: {nth}")

    start_doy = interval * (nth - 1) + 1
    end_doy = start_doy + interval
    if nth == cnt:
        end_doy = 367
    return range(start_doy, end_doy)


def day_of_year_to_date(year: int, day_of_year: int, date_fmt: str = "%Y%m%d") -> str:
    """Convert ``(year, 1-based DOY)`` to a formatted date string."""
    target_date = datetime.date(year, 1, 1) + datetime.timedelta(days=day_of_year - 1)
    return target_date.strftime(date_fmt)
