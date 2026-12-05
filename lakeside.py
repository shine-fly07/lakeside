import numpy as np, pygame

W, H, S = 128, 156, 5


def make_mask():
    yy, xx = np.mgrid[0:S, 0:S] - (S - 1) / 2
    dot = np.where(xx**2 + yy**2 <= (S / 2) ** 2, 255, 70)
    m = np.tile(dot, (H, W)).astype(np.uint8)
    return pygame.surfarray.make_surface(np.dstack([m] * 3).swapaxes(0, 1))


def frame(t):
    Y, X = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3))
    img[:] = (0.55, 0.75, 0.80)                                  # sky
    img[Y > 80] = (0.08, 0.35, 0.45)                             # lake
    rng = np.random.default_rng(int(t * 8))
    img[(Y > 80) & (Y < 120) & (rng.random((H, W)) > 0.99)] = 1  # sparkles
    img[Y > 120 + 2 * np.sin(X * 0.2)] = (0.55, 0.70, 0.15)      # grass
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                      [3, 11, 1, 9], [15, 7, 13, 5]]) / 16
    img = np.floor(img * 7 + np.tile(bayer, (H // 4, W // 4))[..., None]) / 7
    surf = pygame.surfarray.make_surface(
        (np.clip(img, 0, 1) * 255).astype(np.uint8).swapaxes(0, 1))
    a = 0.15 * np.sin(t * 1.8)                                   # swing
    sx, sy = int(70 + 85 * np.sin(a)), int(25 + 85 * np.cos(a))
    for dx in (-10, 10):
        pygame.draw.line(surf, (190, 150, 80), (70 + dx, 25), (sx + dx, sy))
    pygame.draw.rect(surf, (140, 90, 45), (sx - 13, sy, 27, 3))
    return surf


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
