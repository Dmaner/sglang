"""Sparse Prefix Caching (arXiv:2605.05219), exact placement for one prefix family."""

import json
from bisect import bisect_right
from collections import Counter, deque
from functools import lru_cache


def optimal_depths(histogram: dict[int, int], slots: int, grid: int) -> tuple[int, ...]:
    """Maximize saved tokens with a free checkpoint at 0, in O(N log N + M N).

    Depths between grid points contribute to the lower point. An optimum
    only needs occupied bins since any other point can move right for free.
    Adding x[j] after x[i] earns (x[j]-x[i])*tail[j]. For a fixed number
    of checkpoints the previous scores are intercepts of lines of slope
    x[i], queried at -tail[j]. Slopes and queries are both increasing.
    """
    if type(slots) is not int or slots < 0 or type(grid) is not int or grid < 1:
        raise ValueError("invalid checkpoint budget or grid")
    bins = Counter()
    for d, w in histogram.items():
        if type(d) is not int or d < 0 or type(w) is not int or w < 0:
            raise ValueError("depths and frequencies must be nonnegative integers")
        if d >= grid and w:
            bins[d // grid * grid] += w
    x = [0, *sorted(bins)]
    if not slots:
        return ()
    if slots >= len(bins):
        return tuple(x[1:])
    tail = [0] * len(x)
    for j in reversed(range(1, len(x))):
        tail[j] = bins[x[j]] + (tail[j + 1] if j + 1 < len(x) else 0)
    prev = [0] + [d * t for d, t in zip(x[1:], tail[1:])]
    parents = []
    for count in range(2, slots + 1):
        best = [0] * len(x)
        parent = [0] * len(x)
        hull = deque()
        for j in range(count, len(x)):
            i = j - 1
            while len(hull) > 1:
                a, b = hull[-2], hull[-1]
                if (prev[a] - prev[b]) * (x[i] - x[b]) < (prev[b] - prev[i]) * (
                    x[b] - x[a]
                ):
                    break
                hull.pop()
            hull.append(i)
            while len(hull) > 1:
                a, b = hull[0], hull[1]
                if prev[a] - prev[b] > (x[a] - x[b]) * tail[j]:
                    break
                hull.popleft()
            parent[j] = i = hull[0]
            best[j] = prev[i] + (x[j] - x[i]) * tail[j]
        parents.append(parent)
        prev = best
    j = max(range(slots, len(x)), key=prev.__getitem__)
    result = [x[j]]
    for parent in reversed(parents):
        j = parent[j]
        result.append(x[j])
    return tuple(reversed(result))


@lru_cache(maxsize=8)
def _profile(raw: str, grid: int):
    data = json.loads(raw)
    hist = {int(d): w for d, w in data["depths"].items()}
    slots = data["slots"]
    if len(hist) > 4096 or not 1 <= slots <= 64:
        raise ValueError("use at most 4096 depth bins and 1..64 checkpoints")
    points = optimal_depths(hist, slots, grid)
    return data.get("extra_key"), points if sum(hist.values()) >= 2 else ()


def select_boundary(
    raw: str, key: str | None, prefix: int, native: int, grid: int
) -> int | None:
    """One track slot per extend. A planned point is never a cache hit."""
    if prefix % grid:
        return native
    family, points = _profile(raw, grid)
    if key != family or not points:
        return native
    pos = bisect_right(points, native)
    return points[pos - 1] if pos and points[pos - 1] > prefix else None
