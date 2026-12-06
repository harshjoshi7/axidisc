"""Rainflow cycle counting, three-point algorithm of ASTM E1049-85 (reapproved 2017), Sec. 5.4.4."""
from __future__ import annotations

import numpy as np


def reversals(series) -> np.ndarray:
    """Peaks and valleys of a series (turning points), keeping the first and last points."""
    x = np.asarray(series, dtype=float)
    if len(x) < 3:
        return x.copy()
    x = x[np.r_[True, np.diff(x) != 0]]  # drop repeated values
    if len(x) < 3:
        return x
    d = np.diff(x)
    turn = np.where(d[:-1] * d[1:] < 0)[0] + 1
    return x[np.r_[0, turn, len(x) - 1]]


def rainflow(series):
    """Return cycles as tuples (range, mean, count, low, high); count is 1.0 or 0.5."""
    out = []
    stack = []
    for p in reversals(series):
        stack.append(p)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            lo, hi = sorted((stack[-2], stack[-3]))
            if len(stack) == 3:
                out.append((Y, 0.5 * (lo + hi), 0.5, lo, hi))
                stack.pop(0)
            else:
                out.append((Y, 0.5 * (lo + hi), 1.0, lo, hi))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:]):
        lo, hi = sorted((a, b))
        out.append((hi - lo, 0.5 * (lo + hi), 0.5, lo, hi))
    return out
