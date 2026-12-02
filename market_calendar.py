"""
market_calendar.py - US equity-options session calendar (NYSE holidays and early closes).

Used to decide when an expiring equity or ETF option stops trading. Built on pandas' holiday rules
so it needs no extra dependency. Index options are NOT covered: their last trading time depends on
the series (AM- or PM-settled) and its own exchange hours, so callers treat them as unknown.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)

NY = "America/New_York"
OPEN = pd.Timedelta(hours=9, minutes=30)
CLOSE = pd.Timedelta(hours=16)
EARLY_CLOSE = pd.Timedelta(hours=13)  # equity options stop at 1 p.m. ET on early-close days


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        # NYSE does not close on Friday 31 December when New Year's Day falls on a Saturday.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_CAL = NYSEHolidays()


def _day(d) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize(None).normalize() if pd.Timestamp(d).tzinfo else pd.Timestamp(d).normalize()


@lru_cache(maxsize=64)
def _holidays_in(year: int) -> frozenset:
    """All NYSE holidays in one year, computed once (pandas rebuilds its rule cache whenever the
    requested range changes, which per-day lookups across many expiries would do constantly)."""
    return frozenset(_CAL.holidays(pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)))


@lru_cache(maxsize=64)
def _thanksgiving(year: int) -> pd.Timestamp:
    return USThanksgivingDay.dates(pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31))[0]


def is_holiday(d) -> bool:
    day = _day(d)
    return day in _holidays_in(day.year)


def is_trading_day(d) -> bool:
    day = _day(d)
    return day.weekday() < 5 and not is_holiday(day)


def is_early_close(d) -> bool:
    """1 p.m. closes: 3 July, the day after Thanksgiving and 24 December (when they are sessions)."""
    day = _day(d)
    if not is_trading_day(day):
        return False
    if (day.month, day.day) in ((7, 3), (12, 24)):
        return True
    return day == _thanksgiving(day.year) + pd.Timedelta(days=1)


def session_close(d) -> pd.Timestamp:
    """Close of the session on day d (tz-aware, New York)."""
    day = _day(d)
    return (day + (EARLY_CLOSE if is_early_close(day) else CLOSE)).tz_localize(NY)


def last_trading_day(expiry) -> pd.Timestamp:
    """The expiry date, or the previous session when the exchange is closed that day."""
    day = _day(expiry)
    while not is_trading_day(day):
        day -= pd.Timedelta(days=1)
    return day


def equity_option_cutoff(expiry) -> pd.Timestamp:
    """When an expiring equity/ETF option stops trading: its last session's close (4 p.m., or 1 p.m.)."""
    return session_close(last_trading_day(expiry))


def previous_session(d) -> pd.Timestamp:
    """The trading day before d."""
    day = _day(d) - pd.Timedelta(days=1)
    while not is_trading_day(day):
        day -= pd.Timedelta(days=1)
    return day


# Which products' expiring options keep trading after the close changes over time (Cboe's
# extended-session list covers some ETFs and single stocks, up to 4:15 p.m. ET or 1:15 on early
# closes) and isn't available here. So the cutoff is a RANGE: no earlier than the underlying's
# close, no later than 15 minutes after it.
LATE_CLOSE = pd.Timedelta(minutes=15)


def option_close_latest(expiry) -> pd.Timestamp:
    """Latest moment any expiring equity/ETF option can still trade (close + 15 minutes)."""
    return equity_option_cutoff(expiry) + LATE_CLOSE


QUOTE_DELAY = pd.Timedelta(minutes=15)  # Yahoo's advertised options-data delay


def session_quotes_at(ts, delay=QUOTE_DELAY) -> bool:
    """Do 15-minute-delayed quotes retrieved at ts come from the CURRENT session? Only from the
    open + delay until the close + delay: a 9:31 a.m. fetch can still carry the prior session's
    quotes, and Yahoo sends no quote timestamp to tell them apart."""
    t = pd.Timestamp(ts)
    t = t.tz_localize(NY) if t.tzinfo is None else t.tz_convert(NY)
    day = t.tz_localize(None).normalize()
    if not is_trading_day(day):
        return False
    return day.tz_localize(NY) + OPEN + delay <= t < session_close(day) + delay


def market_open_at(ts) -> bool:
    """Is the regular session open at this moment?"""
    t = pd.Timestamp(ts)
    t = t.tz_localize(NY) if t.tzinfo is None else t.tz_convert(NY)
    day = t.tz_localize(None).normalize()
    if not is_trading_day(day):
        return False
    return day.tz_localize(NY) + OPEN <= t < session_close(day)
