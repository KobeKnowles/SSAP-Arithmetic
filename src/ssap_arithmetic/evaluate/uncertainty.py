"""The uncertainty methods.

Plain functions of run values, in plain Python (no SciPy). Every interval is 95 %. Which method
each figure and table uses is chosen where it is made.

| Quantity | Method | Function |
| --- | --- | --- |
| A configuration (N runs) | mean, range and SD; the t-interval | `runs` |
| Between-run variability | SD pooled within configurations; chi-squared | `pooled_sd` |
| Factor contrasts; the round's part vs the holdout | matched differences; t | `paired` |
| Cost contrasts | the same over log ratios, reported as a ratio | `log_ratios` |

A reported value with nothing to estimate from is None, never 0; the methods raise on empty
input, so their callers check for it first. The t and chi-squared quantiles are found by
bisection on the regularised incomplete beta and gamma functions, each a continued fraction
evaluated by the modified Lentz method (Numerical Recipes, 3rd ed., 5.2, 6.2 and 6.4).
"""

import itertools
import math
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "Interval",
    "RunSummary",
    "chi2_quantile",
    "log_ratios",
    "paired",
    "pooled_sd",
    "runs",
    "t_quantile",
]

_LOW, _HIGH = 0.025, 0.975  # a 95 % interval's ends


@dataclass(frozen=True)
class Interval:
    """An estimate with its 95 % interval. None means undefined: nothing to estimate from.

    Attributes:
        estimate: The point estimate.
        low: The interval's lower end.
        high: The interval's upper end.
        n: What it was estimated from, as each method says: pairs or runs.
    """

    estimate: float | None
    low: float | None
    high: float | None
    n: int


@dataclass(frozen=True)
class RunSummary:
    """N runs' values, as the paper's figures and tables show a configuration's.

    Attributes:
        mean: The runs' mean.
        range: The lowest and the highest.
        sd: The SD, over N - 1; None for one run.
        interval: The t-interval around the mean; its ends None for one run.
    """

    mean: float
    range: tuple[float, float]
    sd: float | None
    interval: Interval


# The methods


def runs(values: Sequence[float]) -> RunSummary:
    """N runs' values: their mean, range and SD, and the t-interval mean +/- t(0.975, N - 1) s /
    sqrt(N). With one run, the SD and the interval's ends are undefined."""
    sd = statistics.stdev(values) if len(values) > 1 else None
    return RunSummary(statistics.fmean(values), (min(values), max(values)), sd, _t_interval(values))


def pooled_sd(configurations: Mapping[str, Sequence[float]]) -> Interval:
    """Between-run variability: the SD pooled within configurations, from each one's run values,
    s_p^2 = sum((n_i - 1) s_i^2) / sum(n_i - 1), with the chi-squared interval on
    df = sum(n_i - 1): (sqrt(df s_p^2 / chi2(0.975, df)), sqrt(df s_p^2 / chi2(0.025, df))).
    n is the runs in all."""
    squares, df = 0.0, 0
    for values in configurations.values():
        mean = statistics.fmean(values)
        squares += sum((x - mean) ** 2 for x in values)  # (n_i - 1) s_i^2
        df += len(values) - 1
    return Interval(
        math.sqrt(squares / df),
        math.sqrt(squares / chi2_quantile(_HIGH, df)),
        math.sqrt(squares / chi2_quantile(_LOW, df)),
        sum(len(values) for values in configurations.values()),
    )


def paired(differences: Sequence[float]) -> Interval:
    """The mean of matched pairs' differences, with its t-interval: factor contrasts, the
    configurations paired by their run means, and the round's part against the holdout for one
    configuration (each run's value on the round's part minus its value on the holdout). n is
    the pairs."""
    return _t_interval(differences)


def log_ratios(pairs: Sequence[tuple[float, float]]) -> Interval:
    """Cost contrasts: `paired` over the log of each pair's ratio, first over second, reported
    back as a ratio, so an estimate of 2 means the first costs twice the second (the geometric
    mean ratio). n is the pairs."""
    logged = _t_interval([math.log(first / second) for first, second in pairs])

    def ratio(value: float | None) -> float | None:
        return None if value is None else math.exp(value)

    return Interval(ratio(logged.estimate), ratio(logged.low), ratio(logged.high), logged.n)


# The quantiles


def t_quantile(p: float, df: int) -> float:
    """Student's t quantile: the t with P(T <= t) = p, on `df` degrees of freedom."""
    if p < 0.5:
        return -t_quantile(1 - p, df)
    # For t >= 0, P(T <= t) = 1 - I_x(df / 2, 1 / 2) / 2, with x = df / (df + t^2).
    return _bisect(lambda t: 1 - _beta_cdf(df / (df + t * t), df / 2, 0.5) / 2, p, 0.0, 1.0)


def chi2_quantile(p: float, df: int) -> float:
    """The chi-squared quantile on `df` degrees of freedom: P(X <= x) = P(df / 2, x / 2)."""
    return _bisect(lambda x: _gamma_cdf(df / 2, x / 2), p, 0.0, 1.0)


# Helpers


def _t_interval(values: Sequence[float]) -> Interval:
    """The mean of `values`, with the t-interval mean +/- t(0.975, N - 1) s / sqrt(N); its ends
    undefined for one value."""
    mean, n = statistics.fmean(values), len(values)
    if n < 2:
        return Interval(mean, None, None, n)
    half = t_quantile(_HIGH, n - 1) * statistics.stdev(values) / math.sqrt(n)
    return Interval(mean, mean - half, mean + half, n)


def _bisect(cdf: Callable[[float], float], p: float, low: float, high: float) -> float:
    """The x with cdf(x) = p, for an increasing `cdf`: `high` doubles until cdf(high) >= p, then
    the bracket is halved 100 times, past a double's precision."""
    while cdf(high) < p:
        low, high = high, 2 * high
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if cdf(middle) < p else (low, middle)
    return (low + high) / 2


def _beta_cdf(x: float, a: float, b: float) -> float:
    """The regularised incomplete beta function I_x(a, b), Beta(a, b)'s CDF at x (NR 6.4)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):  # the fraction converges quickly only below this point
        return 1 - _beta_cdf(1 - x, b, a)
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta)
    return front / a * _fraction(_beta_terms(x, a, b))


def _beta_terms(x: float, a: float, b: float) -> Iterator[tuple[float, float]]:
    """I_x(a, b)'s continued fraction, 1 / (1 + d1 / (1 + d2 / ...)), term by term (NR 6.4.5):
    d(2m + 1) = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)), d(2m) = m (b - m) x /
    ((a + 2m - 1)(a + 2m))."""
    yield 1.0, 1.0
    for m in itertools.count():
        if m:
            yield m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), 1.0
        yield -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)), 1.0


def _gamma_cdf(a: float, x: float) -> float:
    """The regularised lower incomplete gamma function P(a, x), Gamma(a)'s CDF at x (NR 6.2):
    its series below a + 1, and one minus Q's continued fraction above."""
    if x <= 0:
        return 0.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1:
        term = total = 1 / a
        n = 0
        while term > total * 1e-16:  # sum of x^n / (a (a + 1) ... (a + n)), NR 6.2.5
            n += 1
            term *= x / (a + n)
            total += term
        return front * total
    return 1 - front * _fraction(_gamma_terms(x, a))


def _gamma_terms(x: float, a: float) -> Iterator[tuple[float, float]]:
    """Q(a, x)'s continued fraction, 1 / (x + 1 - a - 1 (1 - a) / (x + 3 - a - 2 (2 - a) /
    ...)), term by term (NR 6.2.7)."""
    yield 1.0, x + 1 - a
    for i in itertools.count(1):
        yield -i * (i - a), x + 2 * i + 1 - a


def _fraction(terms: Iterator[tuple[float, float]]) -> float:
    """a1 / (b1 + a2 / (b2 + ...)) for the terms (a_i, b_i), by the modified Lentz method (NR
    5.2), to a double's precision."""
    tiny = 1e-300
    value, c, d = tiny, tiny, 0.0
    for a, b in itertools.islice(terms, 10_000):
        d = b + a * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = b + a / c
        c = c if abs(c) > tiny else tiny
        value *= c * d
        if abs(c * d - 1) < 1e-15:
            return value
    raise ArithmeticError("the continued fraction did not converge in 10 000 terms")
