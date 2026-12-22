"""Projection and probability math. Pure functions, no I/O."""
import numpy as np
from scipy.stats import norm

STATS = ["points", "rebounds", "assists", "threes"]
COUNT_STATS = {"rebounds", "assists", "threes"}

DEFAULTS = {
    "min_games": 8,          # fewest prior games needed to make an estimate
    "max_games": 15,         # window of prior games used
    "half_life_games": 5,    # recent games count more: weight halves every 5 games back
    "sd_floor_frac": 0.25,   # spread is never below 25% of the projected mean
    "min_avg_minutes": 20,   # skip players who average fewer minutes than this
    "opp_weight": 0.5,       # how much of the opponent effect to apply
    "opp_clip": (0.85, 1.20) # limit on the opponent adjustment
}


def projection(values, half_life, sd_floor_frac=0.0):
    """Exponentially weighted mean and sd. The most recent game weighs most."""
    v = np.asarray(values, dtype=float)
    w = 0.5 ** (np.arange(len(v))[::-1] / half_life)
    mean = float(np.sum(w * v) / np.sum(w))
    sd = float((np.sum(w * (v - mean) ** 2) / np.sum(w)) ** 0.5)
    return mean, max(sd, sd_floor_frac * abs(mean), 1e-6)


def p_over(mean, sd, line, count):
    """P(stat > line) under a normal model. Count stats get a continuity correction."""
    x = line + 0.5 if count and float(line).is_integer() else line
    return float(1 - norm.cdf(x, loc=mean, scale=sd))


def opponent_factor(allowed_recent, league_avg, weight, clip):
    """Scale a projection by how much the opponent allows versus the league average."""
    if not (allowed_recent and league_avg) or np.isnan(allowed_recent) or np.isnan(league_avg):
        return 1.0
    raw = 1 + weight * (allowed_recent / league_avg - 1)
    return float(min(max(raw, clip[0]), clip[1]))


def typical_line(values):
    """A neutral line at a player's typical output: the median of the window, put on a .5 value."""
    return float(np.floor(np.median(values)) + 0.5)


def hit_rate(values, line):
    """Share of games above the line, smoothed so it is never exactly 0 or 1."""
    v = np.asarray(values, dtype=float)
    return float((np.sum(v > line) + 1) / (len(v) + 2))
