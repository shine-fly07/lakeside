import numpy as np

LOOP_SECONDS = 24.0
SEASON_NAMES = ("summer", "autumn", "late_autumn", "winter")

# Season peak timestamps (seconds) within the 24s loop
SEASON_TIMES = {
    "summer": 0.0,
    "autumn": 6.0,
    "late_autumn": 12.0,
    "winter": 18.0,
}

SEASON_PALETTES = {
    "summer": {
        "sky": np.array([0.55, 0.75, 0.80]),
        "lake": np.array([0.08, 0.35, 0.45]),
        "sparkle": np.array([1.00, 1.00, 1.00]),
        "grass": np.array([0.55, 0.70, 0.15]),
        "grass_shade": np.array([0.44, 0.58, 0.12]),
        "leaf_palette": np.array([
            [0.09, 0.28, 0.13],
            [0.17, 0.44, 0.17],
            [0.30, 0.59, 0.19],
            [0.54, 0.74, 0.22],
        ]),
        "highlight_cap": np.array([0.66, 0.83, 0.28]),
        "foliage_density": 1.0,
        "leaf_fall": 0.0,
        "snow_fall": 0.0,
        "snow_cover": 0.0,
        "ray_strength": 1.0,
        "ray_color": np.array([1.00, 0.96, 0.76]),
        "bloom_strength": 0.62,
        "bloom_threshold": 0.56,
    },
    "autumn": {
        "sky": np.array([0.59, 0.72, 0.77]),
        "lake": np.array([0.10, 0.32, 0.43]),
        "sparkle": np.array([1.00, 0.94, 0.82]),
        "grass": np.array([0.74, 0.58, 0.16]),
        "grass_shade": np.array([0.60, 0.45, 0.12]),
        "leaf_palette": np.array([
            [0.42, 0.10, 0.07],
            [0.66, 0.20, 0.08],
            [0.85, 0.39, 0.09],
            [0.95, 0.64, 0.15],
        ]),
        "highlight_cap": np.array([0.98, 0.78, 0.24]),
        "foliage_density": 0.96,
        "leaf_fall": 1.0,
        "snow_fall": 0.0,
        "snow_cover": 0.0,
        "ray_strength": 0.70,
        "ray_color": np.array([1.00, 0.88, 0.64]),
        "bloom_strength": 0.56,
        "bloom_threshold": 0.57,
    },
    "late_autumn": {
        "sky": np.array([0.55, 0.64, 0.71]),
        "lake": np.array([0.12, 0.28, 0.38]),
        "sparkle": np.array([0.88, 0.90, 0.94]),
        "grass": np.array([0.50, 0.41, 0.18]),
        "grass_shade": np.array([0.40, 0.32, 0.14]),
        "leaf_palette": np.array([
            [0.32, 0.11, 0.08],
            [0.50, 0.19, 0.09],
            [0.66, 0.31, 0.10],
            [0.78, 0.47, 0.14],
        ]),
        "highlight_cap": np.array([0.84, 0.56, 0.18]),
        "foliage_density": 0.11,
        "leaf_fall": 0.35,
        "snow_fall": 0.0,
        "snow_cover": 0.0,
        "ray_strength": 0.30,
        "ray_color": np.array([0.92, 0.88, 0.84]),
        "bloom_strength": 0.38,
        "bloom_threshold": 0.62,
    },
    "winter": {
        "sky": np.array([0.60, 0.69, 0.78]),
        "lake": np.array([0.18, 0.30, 0.42]),
        "sparkle": np.array([0.92, 0.96, 1.00]),
        "grass": np.array([0.87, 0.92, 0.97]),
        "grass_shade": np.array([0.71, 0.80, 0.90]),
        # Fresh green latent palette so winter->summer buds back in green
        "leaf_palette": np.array([
            [0.14, 0.34, 0.15],
            [0.24, 0.50, 0.19],
            [0.38, 0.64, 0.22],
            [0.58, 0.77, 0.25],
        ]),
        "highlight_cap": np.array([0.70, 0.85, 0.30]),
        "foliage_density": 0.0,
        "leaf_fall": 0.0,
        "snow_fall": 1.0,
        "snow_cover": 1.0,
        "ray_strength": 0.12,
        "ray_color": np.array([0.90, 0.94, 1.00]),
        "bloom_strength": 0.22,
        "bloom_threshold": 0.92,
    },
}

_BLEND_KEYS = tuple(SEASON_PALETTES["summer"].keys())


def season_weights(t):
    """Return smooth cyclical weights across the 4 seasons over LOOP_SECONDS."""
    n = len(SEASON_NAMES)
    slot = LOOP_SECONDS / n
    phase = (t % LOOP_SECONDS) / slot
    idx0 = int(np.floor(phase)) % n
    idx1 = (idx0 + 1) % n
    frac = phase - np.floor(phase)

    # Brief hold near each season peak, then smoothstep crossfade to neighbour
    u = float(np.clip((frac - 0.15) / 0.70, 0.0, 1.0))
    alpha = u * u * (3.0 - 2.0 * u)

    weights = np.zeros(n, dtype=np.float64)
    weights[idx0] = 1.0 - alpha
    weights[idx1] = alpha
    return weights


def sample_season(t):
    """Blend palettes and scalar state parameters smoothly at loop time t."""
    weights = season_weights(t)
    out = {}
    for key in _BLEND_KEYS:
        acc = None
        for w, name in zip(weights, SEASON_NAMES):
            if w <= 0.0:
                continue
            val = SEASON_PALETTES[name][key] * w
            acc = val if acc is None else acc + val
        out[key] = acc
    return out


def season_label(t):
    """Return a compact human-readable season label for time t."""
    weights = season_weights(t)
    order = np.argsort(weights)[::-1]
    i0, i1 = int(order[0]), int(order[1])
    n0 = SEASON_NAMES[i0].replace("_", " ").title()
    if weights[i1] < 0.15:
        return n0
    n1 = SEASON_NAMES[i1].replace("_", " ").title()
    return f"{n0} / {n1}"
