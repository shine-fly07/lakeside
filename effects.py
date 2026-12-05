import numpy as np
import pygame
from seasons import LOOP_SECONDS, sample_season

# Exposed effect strength constants
PALETTE_LEVELS = 16          # Bayer quantization grid per channel (16x16x16 LUT)
PALETTE_DEDUP_DIST = 0.025   # Minimum RGB distance between palette entries
SUN_RAY_STRENGTH = 0.50      # Diagonal sun ray blend strength (scaled per season)
HAZE_ALPHA = 0.22            # Soft blurred overlay alpha (0..1) filling dot gaps
BLOOM_RADII = (2, 5, 10)     # Multi-radius bloom kernel radii (canvas pixels)
BLOOM_WEIGHTS = (0.48, 0.34, 0.22)
HUD_ALPHA = 155              # HUD pill backdrop opacity (0..255)


def build_palette_lut(levels=PALETTE_LEVELS):
    """Build a limited cross-season palette and a precomputed 3D RGB lookup table."""
    candidates = []

    # Bark ramp (added first so brown wood tones stay true brown)
    for k in np.linspace(0.0, 1.0, 7):
        candidates.append([0.11 + 0.33 * k, 0.065 + 0.215 * k, 0.04 + 0.13 * k])

    candidates.extend([
        # Swing rope, seat, and snow cap
        [190 / 255.0, 150 / 255.0, 80 / 255.0],
        [140 / 255.0, 90 / 255.0, 45 / 255.0],
        [0.93, 0.96, 1.00],
        # Falling leaves and snowflake depth shades
        [0.60, 0.15, 0.07],
        [0.74, 0.18, 0.08],
        [0.88, 0.38, 0.09],
        [0.95, 0.62, 0.15],
        [0.80, 0.87, 0.96],
        [0.90, 0.94, 0.99],
        [0.98, 0.99, 1.00],
    ])

    # Sample every 1.0s of the 24s loop so crossfade intermediates are represented
    for t in np.linspace(0.0, LOOP_SECONDS, 24, endpoint=False):
        s = sample_season(float(t))
        ray_a = SUN_RAY_STRENGTH * s["ray_strength"]
        candidates.extend([
            s["sky"],
            s["sky"] * (1.0 - 0.5 * ray_a) + s["ray_color"] * (0.5 * ray_a),
            s["sky"] * (1.0 - ray_a) + s["ray_color"] * ray_a,
            s["lake"],
            s["lake"] * (1.0 - 0.35 * ray_a) + s["ray_color"] * (0.35 * ray_a),
            s["sparkle"],
            s["grass"],
            s["grass_shade"],
            0.5 * (s["grass"] + s["grass_shade"]),
            s["highlight_cap"],
        ])
        for row in s["leaf_palette"]:
            candidates.append(row)

    palette = []
    for c in np.clip(np.asarray(candidates, dtype=np.float64), 0.0, 1.0):
        if not palette:
            palette.append(c)
            continue
        dists = np.linalg.norm(np.asarray(palette) - c[None, :], axis=1)
        if np.min(dists) >= PALETTE_DEDUP_DIST:
            palette.append(c)
    palette = np.asarray(palette, dtype=np.float64)

    axis = np.linspace(0.0, 1.0, levels)
    rr, gg, bb = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)

    weights = np.array([0.299, 0.587, 0.114])[None, None, :]
    diff = grid[:, None, :] - palette[None, :, :]
    dist2 = np.sum(weights * diff * diff, axis=-1)
    nearest = np.argmin(dist2, axis=1)
    lut = palette[nearest].reshape(levels, levels, levels, 3)
    return palette, lut


PALETTE, PALETTE_LUT = build_palette_lut(PALETTE_LEVELS)


def apply_palette_dither(img, bayer):
    """Apply Bayer dithering and snap colors via the precomputed palette LUT."""
    scale = PALETTE_LEVELS - 1
    q = np.clip(np.floor(np.clip(img, 0.0, 1.0) * scale + bayer), 0, scale).astype(np.int32)
    return PALETTE_LUT[q[..., 0], q[..., 1], q[..., 2]]


def precompute_sun_rays(w, h):
    """Precompute soft diagonal sun ray intensity map from the upper-left."""
    Y, X = np.mgrid[0:h, 0:w].astype(np.float64)
    theta = np.deg2rad(38.0)
    d = X * np.cos(theta) - Y * np.sin(theta)
    s = X * np.sin(theta) + Y * np.cos(theta)

    shafts = np.clip(
        0.46 + 0.36 * np.sin(d * 0.21 + 0.4) + 0.24 * np.cos(d * 0.45 - 0.8),
        0.0,
        1.0,
    ) ** 1.6
    beam_env = np.exp(-((d - 16.0) / 50.0) ** 2)
    dist_fade = np.exp(-np.maximum(s, 0.0) / 98.0)
    sky_fade = np.clip(1.0 - (Y - 64.0) / 50.0, 0.0, 1.0)
    corner_glow = 0.48 * np.exp(-((X / 54.0) ** 2 + (Y / 46.0) ** 2))

    rays = np.clip((shafts * beam_env * dist_fade + corner_glow) * sky_fade, 0.0, 1.0)
    return rays[..., None]


def apply_sun_rays(img, sun_rays, strength, ray_color):
    """Blend diagonal sun rays into sky/lake behind the willow."""
    a = sun_rays * (SUN_RAY_STRENGTH * strength)
    img[:] = img * (1.0 - a) + ray_color * a


def _blur_1d(arr, radius, axis):
    k = 2 * radius + 1
    pad_edge = [(0, 0)] * arr.ndim
    pad_edge[axis] = (radius, radius)
    padded = np.pad(arr, pad_edge, mode="edge")
    cs = np.cumsum(padded, axis=axis, dtype=np.float32)
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    cs = np.concatenate([np.zeros(zero_shape, dtype=np.float32), cs], axis=axis)
    if axis == 0:
        return (cs[k:, ...] - cs[:-k, ...]) / k
    return (cs[:, k:, ...] - cs[:, :-k, ...]) / k


def fast_blur(arr, radius):
    """Fast separable 2D blur in float32."""
    return _blur_1d(_blur_1d(arr, radius, axis=0), radius, axis=1)


class PostProcessor:
    """Reusable buffers for haze, multi-radius bloom, and toggleable HUD."""

    def __init__(self, w, h, scale):
        self.w = w
        self.h = h
        self.scale = scale
        self.sw = w * scale
        self.sh = h * scale

        self.sun_rays = precompute_sun_rays(w, h)
        self.haze_small = pygame.Surface((max(1, w // 2), max(1, h // 2)))
        self.haze_full = pygame.Surface((self.sw, self.sh))
        self.haze_full.set_alpha(int(round(HAZE_ALPHA * 255)))

        self.bloom_small = pygame.Surface((w, h))
        self.bloom_full = pygame.Surface((self.sw, self.sh))
        self._font = None

    def apply_haze(self, screen, base_surf):
        """Overlay a blurred copy at low alpha to softly fill gaps between dots."""
        pygame.transform.smoothscale(base_surf, self.haze_small.get_size(), self.haze_small)
        pygame.transform.smoothscale(self.haze_small, self.haze_full.get_size(), self.haze_full)
        screen.blit(self.haze_full, (0, 0))

    def apply_bloom(self, screen, pre_dither_img, threshold, strength):
        """Extract bright regions, blur at 3 radii, and add back cleanly."""
        if strength <= 0.005:
            return
        lum = (
            0.2126 * pre_dither_img[..., 0]
            + 0.7152 * pre_dither_img[..., 1]
            + 0.0722 * pre_dither_img[..., 2]
        ).astype(np.float32)
        excess = np.clip((lum - threshold) / max(1.0 - threshold, 0.05), 0.0, 1.0)
        bright = pre_dither_img.astype(np.float32) * (excess ** 1.25)[..., None]

        # Inner radius at full 128x156, mid & wide radii at 2x downsampled grid, combined into 1 blit
        b1 = fast_blur(bright, BLOOM_RADII[0])
        half = 0.25 * (
            bright[0::2, 0::2] + bright[1::2, 0::2] + bright[0::2, 1::2] + bright[1::2, 1::2]
        )
        r2 = max(1, BLOOM_RADII[1] // 2)
        r3 = max(1, BLOOM_RADII[2] // 2)
        wide_h = BLOOM_WEIGHTS[1] * fast_blur(half, r2) + BLOOM_WEIGHTS[2] * fast_blur(half, r3)
        wide_up = np.repeat(np.repeat(wide_h, 2, axis=0), 2, axis=1)

        combined = (BLOOM_WEIGHTS[0] * b1 + wide_up) * strength
        bloom_u8 = (np.clip(combined, 0.0, 1.0) * 255).astype(np.uint8).swapaxes(0, 1)

        pygame.surfarray.blit_array(self.bloom_small, bloom_u8)
        pygame.transform.smoothscale(self.bloom_small, self.bloom_full.get_size(), self.bloom_full)
        screen.blit(self.bloom_full, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_hud(self, screen, t, season_name, leaf_count, flake_count, swing_deg, fps):
        """Draw compact HUD showing time, season, particle count, swing angle, and fps."""
        if self._font is None:
            self._font = pygame.font.SysFont("consolas,monospace", 13) or pygame.font.Font(None, 16)

        if flake_count > 0 and leaf_count > 0:
            p_text = f"leaves:{leaf_count} flakes:{flake_count}"
        elif flake_count > 0:
            p_text = f"flakes:{flake_count}"
        else:
            p_text = f"leaves:{leaf_count}"

        line = f"t:{t:04.1f}s | {season_name} | {p_text} | swing:{swing_deg:+5.1f}deg | {fps:4.1f}fps | [H] hide"
        txt = self._font.render(line, True, (240, 244, 248))
        pad_x, pad_y = 6, 3
        bg = pygame.Surface((txt.get_width() + pad_x * 2, txt.get_height() + pad_y * 2), pygame.SRCALPHA)
        bg.fill((12, 16, 22, HUD_ALPHA))
        x, y = 8, self.sh - bg.get_height() - 8
        screen.blit(bg, (x, y))
        screen.blit(txt, (x + pad_x, y + pad_y))
