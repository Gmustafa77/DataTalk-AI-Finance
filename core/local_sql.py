"""In-process SQL engine for the local CSV data source (no Databricks needed).

The AI workflow generates Databricks (Spark) SQL. When ``DATA_SOURCE=local`` (or ``auto``
without Databricks credentials) the validated SQL runs here instead: the loan CSV is
loaded once into an in-memory SQLite database and every statement is translated from
Spark SQL with a small, deterministic rule set plus user-defined functions:

* ``current_date()`` / ``current_timestamp()``  → SQLite keywords
* ``DATE '2025-01-01'`` literals, ``CAST(x AS DATE|STRING)`` and ``ILIKE``
* ``/`` always performs decimal division (Spark semantics; SQLite would truncate integers)
* Spark functions as UDFs: ``date_format, year, month, quarter, day, dayofmonth, weekofyear,
  datediff, date_add, date_sub, add_months, months_between, date_trunc, trunc, last_day, to_date,
  concat, concat_ws, greatest, least, nvl, if, try_divide, lpad, rpad, format_number, ln, log,
  log10, sqrt, power, pow, exp, floor, ceil, ceiling, mod, pmod, sign, abs`` and the aggregates
  ``stddev, stddev_samp, stddev_pop, variance, var_samp, var_pop, median, percentile,
  percentile_approx, approx_percentile, count_if, any_value, first, last``.

The executor (``core.sql_guard.SqlExecutor``) talks to it through the same DB-API-like
interface as the Databricks connector (``with connect() as conn, conn.cursor() as cur``),
so validation, caching, row caps and everything downstream are unchanged.
"""

from __future__ import annotations

import calendar
import math
import re
import sqlite3
import statistics
import threading
import uuid
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

_lock = threading.Lock()


# ═══════════════════════════════════════════════════════════════════════════════
# Spark → SQLite translation
# ═══════════════════════════════════════════════════════════════════════════════
def _split_literals(sql: str) -> list[tuple[str, bool]]:
    """Split SQL into (chunk, is_literal) parts so rewrites never touch quoted text."""
    parts: list[tuple[str, bool]] = []
    i, start, n = 0, 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            if start < i:
                parts.append((sql[start:i], False))
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:  # doubled quote escape
                        j += 2
                        continue
                    break
                if sql[j] == "\\" and ch != "`":
                    j += 2
                    continue
                j += 1
            parts.append((sql[i:j + 1], True))
            i = start = j + 1
            continue
        i += 1
    if start < n:
        parts.append((sql[start:], False))
    return parts


_CODE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bcurrent_date\s*\(\s*\)", re.I), "CURRENT_DATE"),
    (re.compile(r"\bcurrent_timestamp\s*\(\s*\)", re.I), "CURRENT_TIMESTAMP"),
    (re.compile(r"\bnow\s*\(\s*\)", re.I), "CURRENT_TIMESTAMP"),
    (re.compile(r"\bNOT\s+ILIKE\b", re.I), "NOT LIKE"),
    (re.compile(r"\bILIKE\b", re.I), "LIKE"),
    (re.compile(r"\bAS\s+STRING\b", re.I), "AS TEXT"),
    (re.compile(r"\bAS\s+(?:DOUBLE|FLOAT|DECIMAL\s*\(\s*\d+\s*(?:,\s*\d+\s*)?\)|DECIMAL)\b", re.I), "AS REAL"),
    (re.compile(r"\bAS\s+(?:BIGINT|INT|INTEGER|SMALLINT|TINYINT|LONG)\b", re.I), "AS INTEGER"),
    (re.compile(r"\bTRUE\b", re.I), "1"),
    (re.compile(r"\bFALSE\b", re.I), "0"),
]
_DATE_LITERAL = re.compile(r"\b(?:DATE|TIMESTAMP)\s*$", re.I)
_CAST_DATE = re.compile(r"\bCAST\s*\(", re.I)


def _rewrite_cast_date(sql: str) -> str:
    """``CAST(expr AS DATE)`` → ``to_date(expr)`` (balanced-parenthesis aware)."""
    out, i = [], 0
    while True:
        m = _CAST_DATE.search(sql, i)
        if not m:
            out.append(sql[i:])
            break
        depth, j = 1, m.end()
        quote = None
        while j < len(sql) and depth:
            c = sql[j]
            if quote:
                if c == quote:
                    quote = None
            elif c in ("'", '"', "`"):
                quote = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            j += 1
        inner = sql[m.end():j - 1]
        tail = re.search(r"\s+AS\s+(DATE|TIMESTAMP)\s*$", inner, re.I)
        if tail:
            fn = "to_date" if tail.group(1).upper() == "DATE" else "to_timestamp"
            out.append(sql[i:m.start()] + f"{fn}(" + _rewrite_cast_date(inner[:tail.start()]) + ")")
        else:
            out.append(sql[i:m.end()] + _rewrite_cast_date(inner) + ")")
        i = j
    return "".join(out)


def translate(sql: str) -> str:
    """Translate one Spark SQL SELECT into SQLite SQL."""
    sql = _rewrite_cast_date(sql.strip().rstrip(";"))
    parts = _split_literals(sql)
    out: list[str] = []
    for k, (chunk, literal) in enumerate(parts):
        if literal:
            if chunk.startswith("`"):  # identifier: SQLite accepts backticks; strip catalog qualifiers later
                out.append(chunk)
            else:
                out.append(chunk)
            continue
        for pattern, repl in _CODE_RULES:
            chunk = pattern.sub(repl, chunk)
        chunk = chunk.replace("/", " * 1.0 / ")  # Spark '/' is always decimal division
        # DATE 'yyyy-mm-dd' literal: drop the keyword when the next part is a string literal
        if k + 1 < len(parts) and parts[k + 1][1] and parts[k + 1][0].startswith("'"):
            m = _DATE_LITERAL.search(chunk)
            if m:
                chunk = chunk[:m.start()]
        out.append(chunk)
    return "".join(out)


# ═══════════════════════════════════════════════════════════════════════════════
# UDFs (Spark semantics, NULL-safe)
# ═══════════════════════════════════════════════════════════════════════════════
def _to_dt(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    s = str(v).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m"):
        try:
            return datetime.strptime(s[:26], fmt)
        except ValueError:
            continue
    try:
        return pd.Timestamp(s).to_pydatetime()
    except (ValueError, TypeError):
        return None


def _iso(d: datetime | None) -> str | None:
    return None if d is None else d.strftime("%Y-%m-%d")


_SPARK_TOKENS = [("yyyy", "%Y"), ("YYYY", "%Y"), ("yy", "%y"), ("MMMM", "%B"), ("MMM", "%b"), ("MM", "%m"),
                 ("dd", "%d"), ("HH", "%H"), ("mm", "%M"), ("ss", "%S"), ("EEEE", "%A"), ("EEE", "%a"), ("E", "%a")]


def _date_format(v, fmt):
    d = _to_dt(v)
    if d is None or fmt is None:
        return None
    out, i, f = [], 0, str(fmt)
    while i < len(f):
        if f[i] == "'":  # quoted literal text in Spark patterns
            j = f.find("'", i + 1)
            j = len(f) if j == -1 else j
            out.append(f[i + 1:j])
            i = j + 1
            continue
        if f[i] in "qQ":
            n = 1
            while i + n < len(f) and f[i + n] == f[i]:
                n += 1
            out.append(str((d.month - 1) // 3 + 1))
            i += n
            continue
        for tok, py in _SPARK_TOKENS:
            if f.startswith(tok, i):
                out.append(d.strftime(py))
                i += len(tok)
                break
        else:
            if f[i] == "M":
                out.append(str(d.month))
            elif f[i] == "d":
                out.append(str(d.day))
            else:
                out.append(f[i])
            i += 1
    return "".join(out)


def _add_months(v, n):
    d = _to_dt(v)
    if d is None or n is None:
        return None
    m = d.month - 1 + int(n)
    y, m = d.year + m // 12, m % 12 + 1
    return _iso(datetime(y, m, min(d.day, calendar.monthrange(y, m)[1])))


def _date_trunc(unit, v):
    """Spark ``date_trunc(unit, ts)`` and ``trunc(date, unit)`` (argument order is detected)."""
    if _to_dt(unit) is not None and not _to_dt(v):
        unit, v = v, unit
    d = _to_dt(v)
    if d is None or unit is None:
        return None
    u = str(unit).strip().lower()
    if u in {"year", "yyyy", "yy"}:
        return _iso(datetime(d.year, 1, 1))
    if u in {"quarter", "q"}:
        return _iso(datetime(d.year, 3 * ((d.month - 1) // 3) + 1, 1))
    if u in {"month", "mon", "mm"}:
        return _iso(datetime(d.year, d.month, 1))
    if u == "week":
        return _iso(d - timedelta(days=d.weekday()))
    return _iso(d)


def _months_between(a, b):
    x, y = _to_dt(a), _to_dt(b)
    if x is None or y is None:
        return None
    return round((x.year - y.year) * 12 + (x.month - y.month) + (x.day - y.day) / 31.0, 8)


def _num(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _safe(fn):
    def wrapper(*args):
        try:
            return fn(*args)
        except Exception:  # Spark returns NULL rather than failing for bad inputs
            return None
    return wrapper


_SCALARS: dict[str, tuple[int, Any]] = {
    "date_format": (2, _date_format),
    "to_date": (-1, lambda v, *_: _iso(_to_dt(v))),
    "to_timestamp": (-1, lambda v, *_: None if _to_dt(v) is None else _to_dt(v).strftime("%Y-%m-%d %H:%M:%S")),
    "year": (1, lambda v: None if _to_dt(v) is None else _to_dt(v).year),
    "month": (1, lambda v: None if _to_dt(v) is None else _to_dt(v).month),
    "quarter": (1, lambda v: None if _to_dt(v) is None else (_to_dt(v).month - 1) // 3 + 1),
    "day": (1, lambda v: None if _to_dt(v) is None else _to_dt(v).day),
    "dayofmonth": (1, lambda v: None if _to_dt(v) is None else _to_dt(v).day),
    "dayofweek": (1, lambda v: None if _to_dt(v) is None else (_to_dt(v).isoweekday() % 7) + 1),
    "weekofyear": (1, lambda v: None if _to_dt(v) is None else _to_dt(v).isocalendar()[1]),
    "datediff": (2, lambda a, b: None if _to_dt(a) is None or _to_dt(b) is None else (_to_dt(a) - _to_dt(b)).days),
    "date_add": (2, lambda v, n: None if _to_dt(v) is None or n is None else _iso(_to_dt(v) + timedelta(days=int(n)))),
    "date_sub": (2, lambda v, n: None if _to_dt(v) is None or n is None else _iso(_to_dt(v) - timedelta(days=int(n)))),
    "add_months": (2, _add_months),
    "months_between": (-1, lambda a, b, *_: _months_between(a, b)),
    "date_trunc": (2, _date_trunc),
    "trunc": (2, _date_trunc),
    "last_day": (1, lambda v: None if _to_dt(v) is None else _iso(datetime(
        _to_dt(v).year, _to_dt(v).month, calendar.monthrange(_to_dt(v).year, _to_dt(v).month)[1]))),
    "concat": (-1, lambda *a: None if any(x is None for x in a) else "".join(str(x) for x in a)),
    "concat_ws": (-1, lambda sep, *a: str(sep).join(str(x) for x in a if x is not None)),
    "greatest": (-1, lambda *a: max((x for x in a if x is not None), default=None)),
    "least": (-1, lambda *a: min((x for x in a if x is not None), default=None)),
    "nvl": (2, lambda a, b: b if a is None else a),
    "if": (3, lambda c, a, b: a if c else b),
    "try_divide": (2, lambda a, b: None if _num(a) is None or not _num(b) else _num(a) / _num(b)),
    "lpad": (3, lambda s, n, p: None if s is None else str(s).rjust(int(n), str(p) or " ")[: int(n)]),
    "rpad": (3, lambda s, n, p: None if s is None else str(s).ljust(int(n), str(p) or " ")[: int(n)]),
    "format_number": (2, lambda x, d: None if _num(x) is None else f"{_num(x):,.{int(d)}f}"),
    "ln": (1, lambda x: None if not _num(x) or _num(x) <= 0 else math.log(_num(x))),
    "log10": (1, lambda x: None if not _num(x) or _num(x) <= 0 else math.log10(_num(x))),
    "log": (-1, lambda *a: None if not a else (math.log(_num(a[0])) if len(a) == 1 else math.log(_num(a[1]), _num(a[0])))),
    "sqrt": (1, lambda x: None if _num(x) is None or _num(x) < 0 else math.sqrt(_num(x))),
    "power": (2, lambda a, b: None if _num(a) is None or _num(b) is None else _num(a) ** _num(b)),
    "pow": (2, lambda a, b: None if _num(a) is None or _num(b) is None else _num(a) ** _num(b)),
    "exp": (1, lambda x: None if _num(x) is None else math.exp(_num(x))),
    "floor": (1, lambda x: None if _num(x) is None else math.floor(_num(x))),
    "ceil": (1, lambda x: None if _num(x) is None else math.ceil(_num(x))),
    "ceiling": (1, lambda x: None if _num(x) is None else math.ceil(_num(x))),
    "mod": (2, lambda a, b: None if _num(a) is None or not _num(b) else math.fmod(_num(a), _num(b))),
    "pmod": (2, lambda a, b: None if _num(a) is None or not _num(b) else _num(a) % _num(b)),
    "sign": (1, lambda x: None if _num(x) is None else (x > 0) - (x < 0)),
    "signum": (1, lambda x: None if _num(x) is None else (x > 0) - (x < 0)),
    "initcap": (1, lambda s: None if s is None else str(s).title()),
    "split_part": (3, lambda s, d, i: None if s is None else (str(s).split(str(d)) + [""] * int(i))[int(i) - 1]),
}


class _Collect:
    def __init__(self):
        self.values: list[float] = []

    def step(self, *args):
        v = _num(args[0]) if args else None
        if v is not None:
            self.values.append(v)


class _StdSamp(_Collect):
    def finalize(self):
        return statistics.stdev(self.values) if len(self.values) > 1 else None


class _StdPop(_Collect):
    def finalize(self):
        return statistics.pstdev(self.values) if self.values else None


class _VarSamp(_Collect):
    def finalize(self):
        return statistics.variance(self.values) if len(self.values) > 1 else None


class _VarPop(_Collect):
    def finalize(self):
        return statistics.pvariance(self.values) if self.values else None


class _Median(_Collect):
    def finalize(self):
        return statistics.median(self.values) if self.values else None


class _Percentile:
    def __init__(self):
        self.values: list[float] = []
        self.q = 0.5

    def step(self, value, q=0.5, *_):
        v = _num(value)
        if v is not None:
            self.values.append(v)
        if _num(q) is not None:
            self.q = float(q)

    def finalize(self):
        if not self.values:
            return None
        s = sorted(self.values)
        pos = (len(s) - 1) * min(max(self.q, 0.0), 1.0)
        lo, hi = math.floor(pos), math.ceil(pos)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class _CountIf:
    def __init__(self):
        self.n = 0

    def step(self, cond):
        if cond:
            self.n += 1

    def finalize(self):
        return self.n


class _First:
    def __init__(self):
        self.v, self.seen = None, False

    def step(self, v, *_):
        if not self.seen and v is not None:
            self.v, self.seen = v, True

    def finalize(self):
        return self.v


class _Last:
    def __init__(self):
        self.v = None

    def step(self, v, *_):
        if v is not None:
            self.v = v

    def finalize(self):
        return self.v


_AGGREGATES: dict[str, tuple[int, type]] = {
    "stddev": (1, _StdSamp), "stddev_samp": (1, _StdSamp), "std": (1, _StdSamp), "stddev_pop": (1, _StdPop),
    "variance": (1, _VarSamp), "var_samp": (1, _VarSamp), "var_pop": (1, _VarPop),
    "median": (1, _Median), "percentile": (-1, _Percentile), "percentile_approx": (-1, _Percentile),
    "approx_percentile": (-1, _Percentile), "percentile_cont": (-1, _Percentile),
    "count_if": (1, _CountIf), "any_value": (1, _First), "first": (-1, _First), "first_value": (-1, _First),
    "last": (-1, _Last), "last_value": (-1, _Last),
}


def _register(conn: sqlite3.Connection) -> None:
    for name, (n, fn) in _SCALARS.items():
        conn.create_function(name, n, _safe(fn), deterministic=True)
    for name, (n, cls) in _AGGREGATES.items():
        conn.create_aggregate(name, n, cls)


# ═══════════════════════════════════════════════════════════════════════════════
# Engine + DB-API-like wrappers
# ═══════════════════════════════════════════════════════════════════════════════
class LocalSqlEngine:
    """Holds one in-memory SQLite database with the approved table; hands out connections."""

    def __init__(self, frame: pd.DataFrame, table: str) -> None:
        self.table = table
        self._uri = f"file:datatalk_{uuid.uuid4().hex}?mode=memory&cache=shared"
        self._keeper = sqlite3.connect(self._uri, uri=True, check_same_thread=False)  # keeps the DB alive
        data = frame.copy()
        for col in data.columns:
            if pd.api.types.is_datetime64_any_dtype(data[col]):
                data[col] = data[col].dt.strftime("%Y-%m-%d")
        data.to_sql(table, self._keeper, index=False, if_exists="replace")
        self._keeper.commit()

    def connect(self) -> "LocalConnection":
        conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        _register(conn)
        return LocalConnection(conn, self.table)

    def close(self) -> None:
        self._keeper.close()


class LocalCursor:
    def __init__(self, conn: sqlite3.Connection, table: str) -> None:
        self._cur = conn.cursor()
        self._table = table
        self.description = None

    def _strip_qualifiers(self, sql: str) -> str:
        # `catalog`.`schema`.`table` (or unquoted) → `table`
        pattern = re.compile(r"(?:`?[A-Za-z0-9_]+`?\s*\.\s*){1,2}`?" + re.escape(self._table) + r"`?", re.I)
        return pattern.sub(f"`{self._table}`", sql)

    def execute(self, sql: str, *args):
        with _lock:
            translated = translate(self._strip_qualifiers(sql))
            self._cur.execute(translated)
            self.description = self._cur.description
        return self

    def fetchall(self):
        return self._cur.fetchall()

    def fetchmany(self, size: int):
        return self._cur.fetchmany(size)

    def close(self) -> None:
        self._cur.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class LocalConnection:
    def __init__(self, conn: sqlite3.Connection, table: str) -> None:
        self._conn = conn
        self._table = table

    def cursor(self) -> LocalCursor:
        return LocalCursor(self._conn, self._table)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


__all__ = ["LocalSqlEngine", "LocalConnection", "LocalCursor", "translate"]
