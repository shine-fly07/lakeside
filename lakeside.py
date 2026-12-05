import numpy as np, pygame
from effects import PostProcessor, apply_palette_dither, apply_sun_rays
from seasons import LOOP_SECONDS, sample_season, season_label
from willow import WillowTree, _value_noise_2d

W, H, S = 128, 156, 5

Y, X = np.mgrid[0:H, 0:W]
LAKE_MASK = Y > 80
SPARKLE_MASK = (Y > 80) & (Y < 120)
GRASS_MASK = Y > 120 + 2 * np.sin(X * 0.2)

BAYER = np.tile(
    np.array([[0, 8, 2, 10], [12, 4, 14, 6],
              [3, 11, 1, 9], [15, 7, 13, 5]]) / 16,
    (H // 4, W // 4),
)[..., None]

ROPE_COLOR = np.array([190, 150, 80]) / 255.0
SEAT_COLOR = np.array([140, 90, 45]) / 255.0
SNOW_SEAT_COLOR = np.array([0.93, 0.96, 1.00])

TREE = WillowTree(W, H, loop_seconds=LOOP_SECONDS)
POST = PostProcessor(W, H, S)

# Precompute subtle ground contour & trunk-base shadow mask in [0, 1]
_ground_rng = np.random.default_rng(77)
_snow_drift = _value_noise_2d(H, W, cell_y=7.0, cell_x=18.0, rng=_ground_rng)
_trunk_shadow = np.exp(-(((X - 114.0) / 16.0) ** 2 + ((Y - 127.0) / 6.0) ** 2))
_shore_edge = np.clip(1.0 - (Y - (120.0 + 2.0 * np.sin(X * 0.2))) / 3.0, 0.0, 1.0)
GROUND_SHADE = np.clip(
    0.50 * _trunk_shadow + 0.35 * _shore_edge + 0.25 * (_snow_drift - 0.5),
    0.0,
    1.0,
)[GRASS_MASK, None]


class _Particles:
    """Precomputed seamlessly-looping falling autumn leaves and winter snowflakes."""

    def __init__(self, w, h, loop_seconds, seed=101):
        self.w = w
        self.h = h
        self.loop_seconds = loop_seconds
        rng = np.random.default_rng(seed)

        self.leaves = self._build_leaves(rng, count=42)
        self.snow = self._build_snow(rng)

    def _build_leaves(self, rng, count):
        leaf_colors = np.array([
            [0.74, 0.18, 0.08],
            [0.88, 0.38, 0.09],
            [0.95, 0.62, 0.15],
            [0.60, 0.15, 0.07],
        ])
        shapes = [
            [(0, 0)],
            [(0, 0), (1, 0)],
            [(0, 0), (0, 1)],
            [(0, 0), (1, 1)],
        ]
        x0 = rng.uniform(0.0, self.w, count)
        y0 = rng.uniform(0.0, self.h, count)
        kx = rng.choice([-1, 0, 1], size=count, p=[0.35, 0.45, 0.20])
        ky = rng.integers(2, 5, size=count)
        kf = rng.integers(5, 11, size=count)
        amp = rng.uniform(3.0, 6.5, size=count)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=count)
        thresh = rng.uniform(0.0, 0.72, size=count)
        colors = leaf_colors[rng.integers(0, len(leaf_colors), size=count)]
        shape_ids = rng.integers(0, len(shapes), size=count)

        return self._expand_pixels(
            x0, y0, kx, ky, kf, amp, phase, thresh, colors,
            [shapes[i] for i in shape_ids],
        )

    def _build_snow(self, rng):
        specs = [
            (52, [(0, 0)], (2, 4), (1.5, 3.0), np.array([0.80, 0.87, 0.96])),
            (22, [(0, 0), (1, 0)], (3, 5), (2.5, 4.5), np.array([0.90, 0.94, 0.99])),
            (9, [(0, 0), (1, 0), (0, 1), (1, 1)], (4, 6), (3.5, 6.0), np.array([0.97, 0.99, 1.00])),
            (6, [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)], (4, 7), (4.0, 6.5), np.array([0.99, 0.99, 1.00])),
        ]
        x0_all, y0_all, kx_all, ky_all, kf_all, amp_all, ph_all, th_all, col_all, shp_all = (
            [], [], [], [], [], [], [], [], [], []
        )
        for count, offsets, (ky_lo, ky_hi), (a_lo, a_hi), col in specs:
            x0_all.append(rng.uniform(0.0, self.w, count))
            y0_all.append(rng.uniform(0.0, self.h, count))
            kx_all.append(rng.choice([-1, 0, 1], size=count, p=[0.25, 0.50, 0.25]))
            ky_all.append(rng.integers(ky_lo, ky_hi, size=count))
            kf_all.append(rng.integers(4, 9, size=count))
            amp_all.append(rng.uniform(a_lo, a_hi, size=count))
            ph_all.append(rng.uniform(0.0, 2.0 * np.pi, size=count))
            th_all.append(rng.uniform(0.0, 0.72, size=count))
            col_all.append(np.tile(col, (count, 1)))
            shp_all.extend([offsets] * count)

        return self._expand_pixels(
            np.concatenate(x0_all),
            np.concatenate(y0_all),
            np.concatenate(kx_all),
            np.concatenate(ky_all),
            np.concatenate(kf_all),
            np.concatenate(amp_all),
            np.concatenate(ph_all),
            np.concatenate(th_all),
            np.vstack(col_all),
            shp_all,
        )

    def _expand_pixels(self, x0, y0, kx, ky, kf, amp, phase, thresh, colors, shapes):
        p_idx, ox, oy = [], [], []
        for i, offs in enumerate(shapes):
            for dx, dy in offs:
                p_idx.append(i)
                ox.append(dx)
                oy.append(dy)
        p_idx = np.array(p_idx, dtype=np.int32)
        return {
            "x0": x0,
            "y0": y0,
            "kx": kx,
            "ky": ky,
            "kf": kf,
            "amp": amp,
            "phase": phase,
            "thresh": thresh,
            "colors": colors,
            "p_idx": p_idx,
            "ox": np.array(ox, dtype=np.int32),
            "oy": np.array(oy, dtype=np.int32),
        }

    def _draw_group(self, img, grp, u, intensity):
        if intensity <= 0.01:
            return 0
        alpha_p = np.clip((intensity - grp["thresh"]) / 0.28, 0.0, 1.0)
        count = int(np.sum(alpha_p > 0.01))
        if count == 0:
            return 0
        cx = np.round(
            grp["x0"]
            + grp["kx"] * self.w * u
            + grp["amp"] * np.sin(2.0 * np.pi * grp["kf"] * u + grp["phase"])
        ).astype(np.int32) % self.w
        cy = np.round(grp["y0"] + grp["ky"] * self.h * u).astype(np.int32) % self.h

        idx = grp["p_idx"]
        alpha = alpha_p[idx]
        active = alpha > 0.01
        idx = idx[active]
        px = (cx[idx] + grp["ox"][active]) % self.w
        py = (cy[idx] + grp["oy"][active]) % self.h
        a = alpha[active, None]
        img[py, px] = img[py, px] * (1.0 - a) + grp["colors"][idx] * a
        return count

    def draw(self, img, t, leaf_fall, snow_fall):
        u = (t % self.loop_seconds) / self.loop_seconds
        n_leaves = self._draw_group(img, self.leaves, u, leaf_fall)
        n_snow = self._draw_group(img, self.snow, u, snow_fall)
        return n_leaves, n_snow


PARTICLES = _Particles(W, H, LOOP_SECONDS)


def make_mask():
    yy, xx = np.mgrid[0:S, 0:S] - (S - 1) / 2
    dot = np.where(xx**2 + yy**2 <= (S / 2) ** 2, 255, 70)
    m = np.tile(dot, (H, W)).astype(np.uint8)
    return pygame.surfarray.make_surface(np.dstack([m] * 3).swapaxes(0, 1))


def _draw_line(img, x0, y0, x1, y1, color):
    steps = max(abs(round(x1) - round(x0)), abs(round(y1) - round(y0)), 1) + 1
    xs = np.round(np.linspace(x0, x1, steps)).astype(np.int32)
    ys = np.round(np.linspace(y0, y1, steps)).astype(np.int32)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    img[ys[valid], xs[valid]] = color


def swing_angle(t):
    return 0.15 * np.sin(2.0 * np.pi * 7.0 * (t % LOOP_SECONDS) / LOOP_SECONDS)


def _draw_swing(img, a, snow_cover=0.0):
    (ax1, ay1), (ax2, ay2) = TREE.swing_anchors
    mid_y = 0.5 * (ay1 + ay2)
    base_len = 78.0
    sin_a, cos_a = np.sin(a), np.cos(a)

    l1 = base_len + (mid_y - ay1)
    l2 = base_len + (mid_y - ay2)
    sx1, sy1 = ax1 + l1 * sin_a, ay1 + l1 * cos_a
    sx2, sy2 = ax2 + l2 * sin_a, ay2 + l2 * cos_a

    _draw_line(img, ax1, ay1, sx1, sy1, ROPE_COLOR)
    _draw_line(img, ax2, ay2, sx2, sy2, ROPE_COLOR)

    sy = int(round(0.5 * (sy1 + sy2)))
    sx_min = max(0, int(round(min(sx1, sx2))) - 3)
    sx_max = min(W, int(round(max(sx1, sx2))) + 4)
    img[max(0, sy):min(H, sy + 3), sx_min:sx_max] = SEAT_COLOR

    if snow_cover > 0.01 and sy >= 1 and sx_max - sx_min > 2:
        cap_y0 = max(0, sy - 1)
        img[cap_y0:sy, sx_min + 1:sx_max - 1] = (
            img[cap_y0:sy, sx_min + 1:sx_max - 1] * (1.0 - snow_cover)
            + SNOW_SEAT_COLOR * snow_cover
        )


def render_scene(t):
    season = sample_season(t)
    img = np.empty((H, W, 3), dtype=np.float64)
    img[:] = season["sky"]                                       # sky
    img[LAKE_MASK] = season["lake"]                              # lake

    rng = np.random.default_rng(int((t % LOOP_SECONDS) * 8))
    img[SPARKLE_MASK & (rng.random((H, W)) > 0.99)] = season["sparkle"]

    shade_strength = 0.25 + 0.75 * season["snow_cover"]
    ground_col = (
        season["grass"] * (1.0 - GROUND_SHADE * shade_strength)
        + season["grass_shade"] * (GROUND_SHADE * shade_strength)
    )
    img[GRASS_MASK] = ground_col                                 # grass / snow

    apply_sun_rays(img, POST.sun_rays, season["ray_strength"], season["ray_color"])

    a = swing_angle(t)
    TREE.draw_wood(img)                                          # trunk and branches
    _draw_swing(img, a, season["snow_cover"])                    # swing
    TREE.draw_foliage(
        img,
        t,
        season["leaf_palette"],
        season["highlight_cap"],
        season["foliage_density"],
    )                                                            # canopy and strands
    n_leaves, n_snow = PARTICLES.draw(img, t, season["leaf_fall"], season["snow_fall"])

    pre_dither = img.copy()
    snapped = apply_palette_dither(img, BAYER)                   # dither + palette LUT
    surf = pygame.surfarray.make_surface(
        (np.clip(snapped, 0, 1) * 255).astype(np.uint8).swapaxes(0, 1)
    )
    return surf, pre_dither, season, n_leaves, n_snow, float(np.degrees(a))


def frame(t):
    return render_scene(t)[0]


def compose(screen, mask, t, fps=30.0, show_hud=True):
    surf, pre_dither, season, n_leaves, n_snow, swing_deg = render_scene(t)
    screen.blit(pygame.transform.scale(surf, (W * S, H * S)), (0, 0))
    screen.blit(mask, (0, 0), special_flags=pygame.BLEND_MULT)
    POST.apply_haze(screen, surf)
    POST.apply_bloom(screen, pre_dither, season["bloom_threshold"], season["bloom_strength"])
    if show_hud:
        POST.draw_hud(screen, t, season_label(t), n_leaves, n_snow, swing_deg, fps)


def main():
    pygame.init()
    screen = pygame.display.set_mode((W * S, H * S))
    pygame.display.set_caption("lakeside")
    clock, mask, t, show_hud = pygame.time.Clock(), make_mask(), 0.0, True
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_h:
                show_hud = not show_hud
        fps = clock.get_fps() or 30.0
        compose(screen, mask, t, fps=fps, show_hud=show_hud)
        pygame.display.flip()
        t = (t + clock.tick(30) / 1000) % LOOP_SECONDS
    pygame.quit()


if __name__ == "__main__":
    main()
