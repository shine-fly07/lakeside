import numpy as np, pygame
from willow import WillowTree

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

TREE = WillowTree(W, H)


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


def _draw_swing(img, t):
    (ax1, ay1), (ax2, ay2) = TREE.swing_anchors
    mid_y = 0.5 * (ay1 + ay2)
    base_len = 78.0
    a = 0.15 * np.sin(t * 1.8)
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


def frame(t):
    img = np.empty((H, W, 3), dtype=np.float64)
    img[:] = (0.55, 0.75, 0.80)                                  # sky
    img[LAKE_MASK] = (0.08, 0.35, 0.45)                          # lake
    rng = np.random.default_rng(int(t * 8))
    img[SPARKLE_MASK & (rng.random((H, W)) > 0.99)] = 1          # sparkles
    img[GRASS_MASK] = (0.55, 0.70, 0.15)                         # grass

    TREE.draw_wood(img)                                          # trunk and branches
    _draw_swing(img, t)                                          # swing
    TREE.draw_foliage(img, t)                                    # canopy and strands

    img = np.floor(img * 7 + BAYER) / 7                          # dithering
    return pygame.surfarray.make_surface(
        (np.clip(img, 0, 1) * 255).astype(np.uint8).swapaxes(0, 1))


def main():
    pygame.init()
    screen = pygame.display.set_mode((W * S, H * S))
    pygame.display.set_caption("lakeside")
    clock, mask, t = pygame.time.Clock(), make_mask(), 0.0
    while not any(e.type == pygame.QUIT for e in pygame.event.get()):
        screen.blit(pygame.transform.scale(frame(t), (W * S, H * S)), (0, 0))
        screen.blit(mask, (0, 0), special_flags=pygame.BLEND_MULT)
        pygame.display.flip()
        t += clock.tick(30) / 1000
    pygame.quit()


if __name__ == "__main__":
    main()
