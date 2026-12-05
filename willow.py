import numpy as np

W, H = 128, 156

LOW_BRANCH = ((118.0, 58.0), (98.0, 26.0), (50.0, 24.0), (4.0, 44.0))
HIGH_BRANCH = ((122.0, 28.0), (100.0, 2.0), (56.0, -2.0), (-6.0, 6.0))

# Swing rope attachment parameters on LOW_BRANCH
SWING_U_LEFT = 0.61
SWING_U_RIGHT = 0.44

# Four summer willow foliage shades (shadow -> yellow-green highlight)
LEAF_PALETTE = np.array([
    [0.09, 0.28, 0.13],
    [0.17, 0.44, 0.17],
    [0.30, 0.59, 0.19],
    [0.54, 0.74, 0.22],
], dtype=np.float64)

HIGHLIGHT_CAP = np.array([0.66, 0.83, 0.28], dtype=np.float64)


def cubic_bezier(pts, u):
    """Evaluate a cubic Bezier curve at parameter(s) u in [0, 1]."""
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in pts)
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim > 0:
        u_arr = u_arr[..., None]
    om = 1.0 - u_arr
    return (
        (om ** 3) * p0
        + 3.0 * (om ** 2) * u_arr * p1
        + 3.0 * om * (u_arr ** 2) * p2
        + (u_arr ** 3) * p3
    )


def _value_noise_2d(h, w, cell_y, cell_x, rng):
    """Smooth bilinearly interpolated 2D value noise using numpy only."""
    gh = int(np.ceil(h / cell_y)) + 2
    gw = int(np.ceil(w / cell_x)) + 2
    grid = rng.random((gh, gw))

    yy = np.arange(h, dtype=np.float64) / cell_y
    xx = np.arange(w, dtype=np.float64) / cell_x
    y0 = np.floor(yy).astype(np.int32)
    x0 = np.floor(xx).astype(np.int32)
    fy = (yy - y0)[:, None]
    fx = (xx - x0)[None, :]

    # Smoothstep interpolation
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[(y0 + 1)[:, None], x0[None, :]]
    v01 = grid[y0[:, None], (x0 + 1)[None, :]]
    v11 = grid[(y0 + 1)[:, None], (x0 + 1)[None, :]]

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    return top * (1.0 - fy) + bot * fy


def _rasterize_tapered_curve(h, w, pts, r_start, r_end, steps=180, power=1.1):
    """Return boolean mask and vertical shade offset for a tapered cubic Bezier."""
    u = np.linspace(0.0, 1.0, steps)
    xy = cubic_bezier(pts, u)
    radii = r_end + (r_start - r_end) * ((1.0 - u) ** power)

    mask = np.zeros((h, w), dtype=bool)
    shade = np.zeros((h, w), dtype=np.float64)

    for (px, py), r in zip(xy, radii):
        x0 = max(0, int(np.floor(px - r - 1)))
        x1 = min(w, int(np.ceil(px + r + 2)))
        y0 = max(0, int(np.floor(py - r - 1)))
        y1 = min(h, int(np.ceil(py + r + 2)))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        hit = d2 <= r * r
        mask[y0:y1, x0:x1] |= hit
        # Positive near top of branch (lit), negative near bottom (shadow)
        rel_y = np.clip((py - yy) / max(r, 0.5), -1.0, 1.0)
        shade[y0:y1, x0:x1] = np.where(hit, rel_y, shade[y0:y1, x0:x1])

    return mask, shade


class WillowTree:
    """Precomputes static willow geometry/textures and animates leaves and strands."""

    def __init__(self, w=W, h=H, seed=42):
        self.w = w
        self.h = h
        self.rng = np.random.default_rng(seed)

        # Swing rope anchors directly on the low branch Bezier curve
        self.swing_anchors = (
            tuple(cubic_bezier(LOW_BRANCH, SWING_U_LEFT).tolist()),
            tuple(cubic_bezier(LOW_BRANCH, SWING_U_RIGHT).tolist()),
        )

        # Precompute static bark layer (trunk + branches + twigs)
        self._build_wood()

        # Precompute static canopy mask, colors, and shimmer parameters
        self._build_canopy()

        # Precompute hanging willow strands (back & front layers)
        self._build_strands()

    def _build_wood(self):
        h, w = self.h, self.w
        Y, X = np.mgrid[0:h, 0:w]

        # Trunk on the right edge: wavy left edge, starting x~108-118, flare at base y~127
        y_f = Y[:, 0].astype(np.float64)
        wave = 1.8 * np.sin(y_f * 0.085 + 0.5) + 0.9 * np.sin(y_f * 0.23)
        flare = 10.5 * (np.clip((y_f - 94.0) / 33.0, 0.0, 1.0) ** 2.0)
        x_left = 113.0 + wave - flare  # at y=0: ~113.9, at y=127: ~102.5

        # Subtle root curve at base around y=127
        root_bottom = 127.0 + 1.2 * np.sin((X - 104.0) * 0.45)
        trunk_mask = (X >= x_left[:, None]) & (Y <= root_bottom)

        # Cylindrical trunk shading (left side warmer, right side darker)
        trunk_span = np.maximum(w - x_left[:, None], 1.0)
        u_x = np.clip((X - x_left[:, None]) / trunk_span, 0.0, 1.0)
        trunk_shade = 0.55 - 1.1 * u_x  # ~ +0.55 on left edge, -0.55 on right

        # Two main cubic Bezier limbs
        low_mask, low_shade = _rasterize_tapered_curve(
            h, w, LOW_BRANCH, r_start=3.6, r_end=0.75, steps=200, power=1.15
        )
        high_mask, high_shade = _rasterize_tapered_curve(
            h, w, HIGH_BRANCH, r_start=4.3, r_end=0.85, steps=200, power=1.15
        )

        # Twigs branching off both limbs (anchored directly at Bezier u values)
        twigs = [
            # High branch twigs
            (HIGH_BRANCH, 0.22, (-6, -8), (-12, -12), (-16, -12), 1.6, 0.55),
            (HIGH_BRANCH, 0.40, (-8, 2), (-14, 7), (-18, 12), 1.5, 0.55),
            (HIGH_BRANCH, 0.58, (-10, 4), (-18, 10), (-23, 18), 1.4, 0.50),
            (HIGH_BRANCH, 0.78, (-8, 5), (-14, 12), (-19, 20), 1.3, 0.50),
            # Low branch twigs (left side & trunk side; keep center clear for swing)
            (LOW_BRANCH, 0.16, (-4, -10), (-8, -17), (-11, -21), 1.5, 0.55),
            (LOW_BRANCH, 0.30, (6, 5), (10, 11), (11, 18), 1.4, 0.50),
            (LOW_BRANCH, 0.50, (-5, -6), (-9, -11), (-14, -12), 1.3, 0.50),
            (LOW_BRANCH, 0.72, (-8, 4), (-15, 10), (-20, 17), 1.3, 0.50),
            (LOW_BRANCH, 0.87, (-6, 5), (-11, 12), (-14, 20), 1.1, 0.45),
        ]

        twig_mask = np.zeros((h, w), dtype=bool)
        twig_shade = np.zeros((h, w), dtype=np.float64)
        for parent, u0, d1, d2, d3, r0, r1 in twigs:
            p0 = cubic_bezier(parent, u0)
            pts = (p0, p0 + np.array(d1), p0 + np.array(d2), p0 + np.array(d3))
            tm, ts = _rasterize_tapered_curve(h, w, pts, r0, r1, steps=60, power=1.0)
            twig_mask |= tm
            twig_shade = np.where(tm, ts, twig_shade)

        # Combine wood masks and shading
        wood_mask = trunk_mask | low_mask | high_mask | twig_mask
        wood_shade = np.where(twig_mask, twig_shade * 0.45, 0.0)
        wood_shade = np.where(low_mask, low_shade * 0.55, wood_shade)
        wood_shade = np.where(high_mask, high_shade * 0.55, wood_shade)
        wood_shade = np.where(trunk_mask, trunk_shade, wood_shade)

        # Vertical bark grain from multi-scale stretched noise
        grain_coarse = _value_noise_2d(h, w, cell_y=16.0, cell_x=2.2, rng=self.rng) - 0.5
        grain_fine = _value_noise_2d(h, w, cell_y=7.0, cell_x=1.2, rng=self.rng) - 0.5
        bark_grain = 0.65 * grain_coarse + 0.35 * grain_fine

        # Dark brown bark with grain and directional shading
        base_bark = np.array([0.27, 0.16, 0.10], dtype=np.float64)
        tone = wood_shade * 0.085 + bark_grain * 0.13
        wood_rgb = np.empty((h, w, 3), dtype=np.float64)
        wood_rgb[..., 0] = base_bark[0] + tone * 1.15
        wood_rgb[..., 1] = base_bark[1] + tone * 0.78
        wood_rgb[..., 2] = base_bark[2] + tone * 0.52

        self.wood_mask = wood_mask
        self.wood_rgb = np.clip(wood_rgb, 0.04, 0.50)

    def _build_canopy(self):
        h, w = self.h, self.w
        Y, X = np.mgrid[0:h, 0:w]

        # Build clustered leaf blobs along branches, twigs, and upper crown
        clusters = []

        # Dense upper canopy across high branch (left to right)
        for u in np.linspace(0.02, 0.96, 18):
            px, py = cubic_bezier(HIGH_BRANCH, u)
            for _ in range(3):
                ox = self.rng.uniform(-7.0, 7.0)
                oy = self.rng.uniform(-5.0, 6.0)
                r = self.rng.uniform(4.2, 7.2)
                clusters.append((px + ox, max(0.0, py + oy), r))

        # Crown clusters wrapping top of trunk and upper sky edge
        for cx, cy, r in [
            (114, 5, 8.0), (122, 8, 7.5), (104, 8, 7.5), (92, 6, 7.0),
            (80, 5, 6.5), (118, 20, 7.0), (105, 16, 7.0), (96, 16, 6.5),
            (102, 24, 5.5),
        ]:
            clusters.append((cx, cy, r))

        # Left-side low branch foliage (dense & lush)
        for u in np.linspace(0.66, 0.98, 9):
            px, py = cubic_bezier(LOW_BRANCH, u)
            for _ in range(2):
                ox = self.rng.uniform(-6.0, 6.0)
                oy = self.rng.uniform(-5.0, 5.0)
                r = self.rng.uniform(4.0, 6.4)
                clusters.append((px + ox, py + oy, r))

        # Twig-tip tufts (keep y <= 30 above swing so low branch & rope knots stay visible)
        for cx, cy, r in [
            (55, 21, 4.5), (62, 24, 4.2), (43, 18, 4.8), (68, 17, 4.5),
        ]:
            clusters.append((cx, cy, r))

        # Light upper tufts along middle of low branch (kept above y=30 so branch & swing stay clear)
        for u in np.linspace(0.28, 0.64, 7):
            px, py = cubic_bezier(LOW_BRANCH, u)
            ox = self.rng.uniform(-4.0, 4.0)
            oy = self.rng.uniform(-6.5, -2.5)
            r = self.rng.uniform(3.0, 4.4)
            clusters.append((px + ox, min(py + oy, 28.0), r))

        # Right-side cluster near trunk below low branch start
        for cx, cy, r in [(100, 45, 5.0), (108, 42, 5.5), (103, 52, 4.5)]:
            clusters.append((cx, cy, r))

        canopy_mask = np.zeros((h, w), dtype=bool)
        top_bias = np.zeros((h, w), dtype=np.float64)

        edge_noise = _value_noise_2d(h, w, cell_y=3.0, cell_x=3.0, rng=self.rng) - 0.5
        leaf_tex = _value_noise_2d(h, w, cell_y=2.2, cell_x=2.2, rng=self.rng)
        stipple = self.rng.random((h, w))

        for cx, cy, r in clusters:
            x0 = max(0, int(np.floor(cx - r - 2)))
            x1 = min(w, int(np.ceil(cx + r + 3)))
            y0 = max(0, int(np.floor(cy - r - 2)))
            y1 = min(h, int(np.ceil(cy + r + 3)))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            # Slightly wider horizontal ellipses for weeping foliage puffs
            dist = np.sqrt(((xx - cx) / 1.15) ** 2 + (yy - cy) ** 2)
            noisy_r = r + 2.2 * edge_noise[y0:y1, x0:x1]
            # Feathered outer edge with tiny sky gaps
            inside = (dist <= noisy_r) & ~((dist > noisy_r - 1.1) & (stipple[y0:y1, x0:x1] > 0.62))
            canopy_mask[y0:y1, x0:x1] |= inside
            local_top = np.clip((cy - yy) / max(r, 1.0), -1.0, 1.0)
            top_bias[y0:y1, x0:x1] = np.where(
                inside, np.maximum(top_bias[y0:y1, x0:x1], local_top), top_bias[y0:y1, x0:x1]
            )

        # Keep central swing/lake corridor unobstructed below y=35
        corridor = (X >= 47) & (X <= 91) & (Y >= 35)
        canopy_mask &= ~corridor

        # Lighting score: upper-left gets yellow-green highlights
        light = (
            0.48 * (1.0 - X / w)
            + 0.38 * (1.0 - np.clip(Y / 56.0, 0.0, 1.0))
            + 0.22 * top_bias
            + 0.28 * (leaf_tex - 0.5)
        )

        # Quantize into 4 discrete leaf shades
        shade_idx = np.zeros((h, w), dtype=np.int32)
        shade_idx[light > 0.34] = 1
        shade_idx[light > 0.52] = 2
        shade_idx[light > 0.72] = 3

        cy, cx = np.where(canopy_mask)
        self.canopy_y = cy
        self.canopy_x = cx
        self.canopy_base_rgb = LEAF_PALETTE[shade_idx[cy, cx]]

        # Precompute subtle shimmer targets for ~32% of canopy pixels
        shimmer_pick = self.rng.random(len(cy)) < 0.32
        self.shimmer_y = cy[shimmer_pick]
        self.shimmer_x = cx[shimmer_pick]
        s_idx = shade_idx[self.shimmer_y, self.shimmer_x]
        self.shimmer_base = LEAF_PALETTE[s_idx]
        alt = np.where(
            s_idx[:, None] < 3,
            LEAF_PALETTE[np.minimum(s_idx + 1, 3)],
            HIGHLIGHT_CAP,
        )
        self.shimmer_alt = alt
        # Group shimmer phases spatially on a 2x2 grid so leaf dabs shimmer cohesively
        phase_grid = self.rng.uniform(0.0, 2.0 * np.pi, (h // 2 + 1, w // 2 + 1))
        self.shimmer_phase = phase_grid[self.shimmer_y // 2, self.shimmer_x // 2]

    def _build_strands(self):
        # Collect strand specs: (x0, y0, length, depth_layer, shade_idx)
        # Mostly on the left half (x=1..46), short high wisps over swing, and framing on right
        specs = []

        # Left-half cascading strands anchored along high & low branches
        for x0 in range(2, 46, 2):
            # Map x0 approximately onto high/low branch y
            u_high = np.clip(1.0 - (x0 + 4.0) / 128.0, 0.05, 0.96)
            _, hy = cubic_bezier(HIGH_BRANCH, u_high)
            u_low = np.clip(1.0 - (x0 - 4.0) / 114.0, 0.05, 0.99)
            _, ly = cubic_bezier(LOW_BRANCH, u_low)

            # Back strand from high branch
            if x0 % 4 == 0:
                max_len = 74 - int(x0 * 0.45)
                length = int(self.rng.integers(max(22, max_len - 22), max(26, max_len)))
                specs.append((x0, int(max(2, hy + 2)), length, 0, int(self.rng.integers(0, 2))))

            # Front/mid strand from low branch (or upper-left canopy)
            y_start = int(ly + self.rng.integers(-2, 4))
            # Longer near far-left shore (x=2..30), tapering shorter approaching swing (x=32..45)
            if x0 < 30:
                length = int(self.rng.integers(26, 56))
            else:
                length = int(self.rng.integers(14, 34))
            shade = int(self.rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
            if x0 < 24 and shade < 2 and self.rng.random() < 0.5:
                shade = 3
            specs.append((x0, y_start, length, 1, shade))

        # High short wisps across the top (x=48..88), ending well above swing (y < 24)
        for x0 in range(48, 90, 5):
            u_high = np.clip(1.0 - (x0 + 4.0) / 128.0, 0.10, 0.80)
            _, hy = cubic_bezier(HIGH_BRANCH, u_high)
            y_start = int(max(1, hy + 2))
            length = int(self.rng.integers(7, 14))
            shade = int(self.rng.choice([1, 2]))
            specs.append((x0, y_start, length, 1, shade))

        # Right-side strands framing the trunk, anchored on low branch / right canopy
        for x0 in range(95, 113, 3):
            u_low = np.clip(1.0 - (x0 - 4.0) / 114.0, 0.04, 0.30)
            _, ly = cubic_bezier(LOW_BRANCH, u_low)
            y_start = int(ly + self.rng.integers(0, 4))
            length = int(self.rng.integers(18, 36))
            shade = int(self.rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
            specs.append((x0, y_start, length, 1 if x0 < 105 else 0, shade))

        self.strand_layers = {}
        for layer in (0, 1):
            bx, by, sw, ph, fr, am, cols = [], [], [], [], [], [], []
            layer_specs = [s for s in specs if s[3] == layer]
            # Sort by shade so brighter strands draw over darker strands
            layer_specs.sort(key=lambda s: s[4])
            for x0, y0, length, _, shade in layer_specs:
                phase = self.rng.uniform(0.0, 2.0 * np.pi)
                freq = self.rng.uniform(1.35, 1.95)
                amp = self.rng.uniform(1.8, 3.6) * min(1.0, length / 35.0)
                base_col = LEAF_PALETTE[shade]
                alt_col = LEAF_PALETTE[min(shade + 1, 3)]

                for dy in range(length):
                    py = y0 + dy
                    if py < 0 or py >= self.h:
                        continue
                    # Feather out the very tip
                    if dy > length - 4 and self.rng.random() < 0.35:
                        continue
                    w_sway = (dy / max(length - 1, 1)) ** 1.4
                    bx.append(x0)
                    by.append(py)
                    sw.append(w_sway)
                    ph.append(phase)
                    fr.append(freq)
                    am.append(amp)
                    cols.append(base_col)

                    # Alternating pixel-art willow leaf ticks along the strand
                    if 2 <= dy < length - 2 and dy % 3 == 0:
                        tick_dx = -1 if (dy // 3) % 2 == 0 else 1
                        bx.append(x0 + tick_dx)
                        by.append(py)
                        sw.append(w_sway)
                        ph.append(phase)
                        fr.append(freq)
                        am.append(amp)
                        cols.append(alt_col if tick_dx < 0 else base_col)

            self.strand_layers[layer] = {
                "x": np.array(bx, dtype=np.int32),
                "y": np.array(by, dtype=np.int32),
                "weight": np.array(sw, dtype=np.float64),
                "phase": np.array(ph, dtype=np.float64),
                "freq": np.array(fr, dtype=np.float64),
                "amp": np.array(am, dtype=np.float64),
                "color": np.array(cols, dtype=np.float64),
            }

    def draw_wood(self, img):
        """Draw static trunk, main Bezier branches, and twigs onto img."""
        img[self.wood_mask] = self.wood_rgb[self.wood_mask]

    def _draw_strand_layer(self, img, layer, t):
        d = self.strand_layers[layer]
        if d["x"].size == 0:
            return
        dx = np.round(
            d["amp"] * d["weight"] * np.sin(t * d["freq"] + d["phase"])
        ).astype(np.int32)
        sx = d["x"] + dx
        sy = d["y"]
        valid = (sx >= 0) & (sx < self.w) & (sy >= 0) & (sy < self.h)
        img[sy[valid], sx[valid]] = d["color"][valid]

    def draw_foliage(self, img, t):
        """Draw back strands, shimmering canopy, and front strands onto img."""
        self._draw_strand_layer(img, 0, t)

        # Static canopy base
        img[self.canopy_y, self.canopy_x] = self.canopy_base_rgb

        # Subtle leaf shimmer
        shimmer_w = np.clip(
            (np.sin(t * 2.2 + self.shimmer_phase) - 0.15) * 0.85, 0.0, 1.0
        )[:, None]
        img[self.shimmer_y, self.shimmer_x] = (
            self.shimmer_base * (1.0 - shimmer_w) + self.shimmer_alt * shimmer_w
        )

        self._draw_strand_layer(img, 1, t)
