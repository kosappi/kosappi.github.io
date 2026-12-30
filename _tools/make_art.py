"""Draws every picture in img/game from scratch (nothing is taken from a game).

Usage: pip install numpy pillow && python3 _tools/make_art.py
Buildings, trees and animals are small 3D shapes, ray marched at sprite size.
"""
import os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img", "game")
rng = np.random.default_rng(1995)


def noise(h, w, cell, seed):
    """Smooth value noise in 0..1."""
    r = np.random.default_rng(seed)
    g = r.random((h // cell + 3, w // cell + 3))
    y, x = np.mgrid[0:h, 0:w] / cell
    yi, xi = y.astype(int), x.astype(int)
    fy, fx = y - yi, x - xi
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[yi, xi] * (1 - fx) + g[yi, xi + 1] * fx
    b = g[yi + 1, xi] * (1 - fx) + g[yi + 1, xi + 1] * fx
    return a * (1 - fy) + b * fy


# ---- 3D shapes (signed distances) -------------------------------------------

def box(p, c, s):
    q = np.abs(p - np.array(c)) - np.array(s) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def cyl(p, c, r, h, top=None):
    """Upright cylinder standing on c. `top` gives a different upper radius."""
    d = p - np.array(c)
    t = np.clip(d[..., 2] / h, 0, 1)
    rad = r + ((r if top is None else top) - r) * t
    q = np.hypot(d[..., 0], d[..., 1]) - rad
    return np.maximum(q * (0.9 if top is None else 0.75), np.abs(d[..., 2] - h / 2) - h / 2)


def gable(p, c, w, l, h):
    """Roof with its ridge along y, standing on c."""
    d = p - np.array(c)
    n = np.hypot(h, w / 2)
    side = (np.abs(d[..., 0]) * h + d[..., 2] * w / 2 - h * w / 2) / n
    return np.maximum.reduce([side, np.abs(d[..., 1]) - l / 2, -d[..., 2]])


def ball(p, c, r):
    r = np.array(r) * np.ones(3)
    return (np.linalg.norm((p - np.array(c)) / r, axis=-1) - 1) * r.min()


# ---- materials ---------------------------------------------------------------

STONE, ROOF, WOOD, DOOR, GOLD, GLOW, LEAF, WOOL, SKIN, CLOTH, ROCK, TRIM = range(12)
COLORS = {
    STONE: (168, 164, 156), ROOF: (44, 84, 196), WOOD: (126, 84, 44), DOOR: (44, 28, 20),
    GOLD: (240, 196, 48), GLOW: (150, 236, 255), LEAF: (40, 104, 36), WOOL: (232, 228, 214),
    SKIN: (216, 160, 116), CLOTH: (52, 92, 208), ROCK: (140, 120, 96), TRIM: (206, 200, 186),
}


def shade_texture(p, m):
    """Brightness factor that adds bricks, shingles and planks."""
    f = np.ones(m.shape)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    row = np.floor(z / 0.21)
    along = x + y + row * 0.23
    joint = (np.mod(z, 0.21) < 0.05) | (np.mod(along, 0.46) < 0.06)
    tone = np.mod(np.sin(np.floor(along / 0.46) * 12.9 + row * 78.2) * 43758.5, 1)
    f = np.where(m == STONE, np.where(joint, 0.74, 0.92 + 0.2 * tone), f)
    srow = np.floor(z / 0.17)
    stone = np.mod(np.sin(np.floor((x + y) / 0.2 + srow * 0.5) * 7.3 + srow * 31.7) * 9631.7, 1)
    f = np.where(m == ROOF, np.where(np.mod(z, 0.17) < 0.055, 0.66, 0.9 + 0.3 * stone), f)
    f = np.where(m == WOOD, np.where(np.mod(x + y, 0.2) < 0.06, 0.7, 1.0), f)
    return f


def render(parts, w, h, scale, turn=28, ground=None, seed=0, pitch=48):
    """Ray marches parts [(material, distance function)] into an RGBA sprite."""
    a, e = np.radians(turn), np.radians(pitch)
    view = np.array([0, np.cos(e), -np.sin(e)])
    up = np.array([0, np.sin(e), np.cos(e)])
    sx, sy = np.meshgrid((np.arange(w) + 0.5 - w / 2) / scale, (h * 0.66 - np.arange(h) - 0.5) / scale)
    o = sx[..., None] * np.array([1, 0, 0]) + sy[..., None] * up - view * 14
    spin = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def field(q):
        return np.stack([f(q) for _, f in parts])

    def march(o, d, steps, far):
        t = np.full(o.shape[:-1], 0.02)
        hit = np.zeros(t.shape, bool)
        for _ in range(steps):
            dist = field(o + d * t[..., None]).min(0)
            hit |= dist < 0.012
            t = np.where(hit | (t > far), t, t + np.maximum(dist, 0.012) * 0.8)
        return t, hit

    o, view, light = o @ spin.T, spin @ view, spin @ (np.array([-0.62, -0.42, 0.78]) / 1.082)
    t, hit = march(o, view, 150, 30)
    p = o + view * t[..., None]
    floor = -o[..., 2] / view[2]
    hit &= t < floor + 0.02
    g = o + view * floor[..., None]
    mat = np.array([m for m, _ in parts])[field(p).argmin(0)]
    n = np.stack([field(p + d).min(0) - field(p - d).min(0) for d in np.eye(3) * 0.01], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    _, dark = march(p + n * 0.05, light, 45, 9)
    _, dark_floor = march(g + np.array([0, 0, 0.03]), light, 45, 9)
    lum = 0.42 + np.where(dark, 0, np.clip(n @ light, 0, 1)) * 0.82
    lum = np.where(mat == GLOW, 1.15, lum) * shade_texture(p, mat)
    lum += (np.random.default_rng(seed).random(lum.shape) - 0.5) * 0.09
    base = np.array([COLORS[i] for i in range(len(COLORS))], float)[mat]
    rgb = base * lum[..., None]
    # Shadows go blue, highlights go warm
    rgb += np.where(lum[..., None] < 0.6, np.array([-6, -4, 12]), np.array([8, 4, -6]))
    # Dark contour
    pad = np.pad(hit, 1)
    edge = hit & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    rgb = np.where(edge[..., None], rgb * 0.42, rgb)
    alpha = np.where(hit, 255, np.where(dark_floor, 105, 0))
    rgb = np.where(hit[..., None], rgb, np.array([8, 14, 10]))
    if ground:
        # A trodden patch of earth under the building
        k = (np.abs(g[..., 0]) / ground[0]) ** 4 + (np.abs(g[..., 1]) / ground[1]) ** 4
        speck = noise(h, w, 3, seed + 5) * 0.6 + np.random.default_rng(seed + 6).random((h, w)) * 0.4
        dirt = ~hit & (k + (speck - 0.5) * 0.9 < 1)
        earth = np.array([134, 98, 58]) * (0.72 + speck[..., None] * 0.5)
        earth = np.where(dark_floor[..., None], earth * 0.55, earth)
        rgb = np.where(dirt[..., None], earth, rgb)
        alpha = np.where(dirt, 255, alpha)
    rgb = np.clip(np.round(rgb / 12) * 12, 0, 255)
    return Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), "RGBA")


def flag(x, y, z):
    return [(WOOD, lambda p: cyl(p, (x, y, z), 0.05, 0.9)),
            (ROOF, lambda p: box(p, (x + 0.3, y, z + 0.7), (0.55, 0.06, 0.34)))]


def tower(x, y, r, h, roof):
    return [(STONE, lambda p: cyl(p, (x, y, 0), r, h)),
            (TRIM, lambda p: cyl(p, (x, y, h - 0.12), r + 0.09, 0.2)),
            (ROOF, lambda p: cyl(p, (x, y, h + 0.08), r + 0.16, roof, 0.01)),
            (GOLD, lambda p: ball(p, (x, y, h + roof + 0.1), 0.1))]


def windows(points):
    return [(DOOR, lambda p, c=c: box(p, c, (0.2, 0.2, 0.36))) for c in points]


def buildings():
    hall = [(STONE, lambda p: box(p, (0, 0.3, 0.85), (3.0, 2.6, 1.7))),
            (TRIM, lambda p: box(p, (0, 0.3, 1.7), (3.14, 2.74, 0.12))),
            (ROOF, lambda p: gable(p, (0, 0.3, 1.74), 3.3, 2.9, 1.35)),
            (STONE, lambda p: box(p, (0, -1.15, 0.7), (1.25, 0.6, 1.4))),
            (ROOF, lambda p: gable(p, (0, -1.15, 1.4), 1.5, 0.8, 0.7)),
            (DOOR, lambda p: box(p, (0, -1.42, 0.42), (0.62, 0.12, 0.84))),
            (GOLD, lambda p: box(p, (0, -1.43, 0.92), (0.74, 0.14, 0.12)))]
    hall += tower(-1.55, -0.95, 0.48, 2.1, 1.0) + tower(1.55, -0.95, 0.48, 2.1, 1.0)
    hall += windows([(-0.9, -1.0, 1.1), (0.9, -1.0, 1.1), (-1.5, 0.3, 1.0), (-1.5, 1.0, 1.0)])
    hall += flag(0, 0.3, 3.0)

    school = [(STONE, lambda p: box(p, (0.35, 0.3, 0.65), (1.9, 3.1, 1.3))),
              (TRIM, lambda p: box(p, (0.35, 0.3, 1.3), (2.02, 3.22, 0.1))),
              (ROOF, lambda p: gable(p, (0.35, 0.3, 1.34), 2.2, 3.4, 1.35)),
              (STONE, lambda p: box(p, (-0.95, -1.0, 1.3), (1.0, 1.0, 2.6))),
              (TRIM, lambda p: box(p, (-0.95, -1.0, 2.6), (1.16, 1.16, 0.14))),
              (ROOF, lambda p: np.maximum.reduce([gable(p, (-0.95, -1.0, 2.66), 1.24, 1.24, 1.3),
                                                  gable(p[..., [1, 0, 2]], (-1.0, -0.95, 2.66), 1.24, 1.24, 1.3)])),
              (GOLD, lambda p: ball(p, (-0.95, -1.0, 4.0), 0.12)),
              (GOLD, lambda p: ball(p, (-0.95, -1.5, 2.1), (0.22, 0.12, 0.22))),
              (DOOR, lambda p: box(p, (0.55, -1.25, 0.4), (0.56, 0.12, 0.8))),
              (WOOD, lambda p: box(p, (0.55, -1.3, 0.85), (0.7, 0.2, 0.1)))]
    school += windows([(-0.95, -1.5, 1.2), (-1.45, -1.0, 1.4), (-0.6, 0.3, 0.7), (-0.6, 1.0, 0.7), (-0.6, 1.6, 0.7)])

    lab = [(STONE, lambda p: cyl(p, (0, 0, 0), 1.05, 2.7, 0.72)),
           (TRIM, lambda p: cyl(p, (0, 0, 2.6), 1.0, 0.16)),
           (STONE, lambda p: cyl(p, (0, 0, 2.75), 0.92, 0.7)),
           (ROOF, lambda p: cyl(p, (0, 0, 3.4), 1.16, 1.5, 0.01)),
           (GLOW, lambda p: ball(p, (0, 0, 5.02), 0.2)),
           (STONE, lambda p: box(p, (1.25, 0.1, 0.5), (1.2, 1.3, 1.0))),
           (ROOF, lambda p: gable(p, (1.25, 0.1, 1.0), 1.4, 1.5, 0.7)),
           (GLOW, lambda p: box(p, (0, -0.9, 3.08), (0.28, 0.2, 0.36))),
           (GLOW, lambda p: box(p, (-0.86, -0.3, 3.08), (0.2, 0.28, 0.36))),
           (DOOR, lambda p: box(p, (0, -1.0, 0.42), (0.5, 0.2, 0.84))),
           (GLOW, lambda p: box(p, (0, -0.9, 1.7), (0.2, 0.2, 0.34)))]
    return {"works": render(hall, 112, 112, 21, 28, (2.5, 2.3), 1),
            "education": render(school, 112, 112, 21, 28, (2.1, 2.5), 2),
            "research": render(lab, 112, 112, 20, 28, (2.3, 1.9), 3)}


def tree(seed):
    r = np.random.default_rng(seed)
    parts = [(WOOD, lambda p: cyl(p, (0, 0, 0), 0.12, 0.6))]
    for i in range(4):
        rad, z = 0.78 - i * 0.17, 0.35 + i * 0.52
        x, y = r.uniform(-0.05, 0.05, 2)
        parts.append((LEAF, lambda p, rad=rad, z=z, x=x, y=y: cyl(p, (x, y, z), rad, 0.85, 0.03)))
    return render(parts, 32, 42, 12.5, seed * 20, None, seed)


def sheep(flip):
    s = render([(WOOL, lambda p: ball(p, (0, 0, 0.5), (0.62, 0.38, 0.36))),
                (DOOR, lambda p: ball(p, (-0.66, -0.05, 0.62), (0.2, 0.17, 0.19))),
                (DOOR, lambda p: np.minimum(cyl(p, (-0.3, -0.15, 0), 0.07, 0.3), cyl(p, (0.3, -0.15, 0), 0.07, 0.3)))],
               20, 18, 10, 15, None, 7)
    return s.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else s


def worker():
    return render([(CLOTH, lambda p: cyl(p, (0, 0, 0.3), 0.27, 0.6, 0.2)),
                   (SKIN, lambda p: ball(p, (0, 0, 1.1), 0.21)),
                   (WOOD, lambda p: cyl(p, (0, 0, 1.18), 0.27, 0.18, 0.08)),
                   (DOOR, lambda p: np.minimum(cyl(p, (-0.13, 0, 0), 0.1, 0.35), cyl(p, (0.13, 0, 0), 0.1, 0.35))),
                   (WOOD, lambda p: cyl(p, (0.36, -0.1, 0.2), 0.05, 1.0)),
                   (TRIM, lambda p: box(p, (0.36, -0.1, 1.15), (0.36, 0.1, 0.16)))], 22, 26, 14, 10, None, 8)


def mine():
    return render([(ROCK, lambda p: ball(p, (0, 0.2, 0), (1.7, 1.4, 1.35))),
                   (ROCK, lambda p: ball(p, (-0.9, 0.3, 0), (1.0, 0.9, 1.7))),
                   (ROCK, lambda p: ball(p, (1.0, 0.1, 0), (0.9, 0.9, 1.05))),
                   (DOOR, lambda p: ball(p, (0.1, -1.0, 0.2), (0.52, 0.4, 0.66))),
                   (WOOD, lambda p: np.minimum(box(p, (-0.45, -1.25, 0.45), (0.14, 0.2, 0.9)), box(p, (0.65, -1.25, 0.45), (0.14, 0.2, 0.9)))),
                   (WOOD, lambda p: box(p, (0.1, -1.25, 0.95), (1.4, 0.22, 0.16))),
                   (GOLD, lambda p: np.minimum(ball(p, (-0.85, -1.2, 0.1), 0.24), ball(p, (1.05, -1.2, 0.1), 0.28))),
                   (GOLD, lambda p: np.minimum(ball(p, (-0.9, -0.45, 1.05), 0.2), ball(p, (0.7, -0.7, 0.75), 0.18)))],
                  72, 62, 16, 10, (2.0, 1.6), 9)


# ---- map -----------------------------------------------------------------------

def world(w=960, h=600):
    y, x = np.mgrid[0:h, 0:w]
    speck = np.random.default_rng(4).random((h, w))
    big, mid, fine = noise(h, w, 60, 1), noise(h, w, 14, 2), noise(h, w, 4, 3)

    grass = np.array([[36, 84, 24], [44, 96, 28], [52, 108, 32], [64, 120, 40]])
    tone = np.clip((big * 0.35 + mid * 0.35 + fine * 0.3 + (speck - 0.5) * 0.35) * 6 - 1.1, 0, 3).astype(int)
    img = grass[tone].astype(float)
    earth = np.array([[104, 76, 40], [120, 88, 48], [136, 100, 56], [148, 112, 68]])
    etone = np.clip((mid * 0.4 + fine * 0.4 + speck * 0.35) * 5 - 0.9, 0, 3).astype(int)

    # Trodden road between the buildings, and a few bare patches
    road = np.abs(y - (218 + 34 * np.sin(x / 62) + (mid - 0.5) * 26)) - 10
    bare = (road + (fine - 0.5) * 14 < 0) | (big * 0.6 + mid * 0.4 > 0.74)
    img = np.where(bare[..., None], earth[etone], img)

    # Sea along the bottom
    coast = 345 + 26 * np.sin(x / 85 + 0.6) + 14 * np.sin(x / 31) + (mid - 0.5) * 30 - np.maximum(0, x - 520) * 0.25
    depth = y - coast + (fine - 0.5) * 9
    img = np.where((depth > -13)[..., None], earth[etone] * 0.96, img)
    img = np.where((depth > -3)[..., None], earth[etone] * 0.55, img)
    sea = np.array([[12, 44, 84], [16, 52, 96], [20, 60, 108], [44, 96, 140]])
    wave = noise(h, w * 1, 5, 11) * 0.6 + noise(h, w, 18, 12) * 0.5 + (speck - 0.5) * 0.12
    img = np.where((depth > 1)[..., None], sea[np.clip(wave * 5 - 1.2, 0, 3).astype(int)], img)
    img = np.where(((depth > 1) & (depth < 4))[..., None], np.array([120, 168, 188]), img)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")

    # Forest: dense at the top, on the far right and in a few groves
    trees = [tree(i) for i in range(5)]
    grove = noise(h, w, 46, 21)
    spots = []
    for ty in range(-6, h, 9):
        for tx in range(-8, w + 8, 14):
            jx, jy = tx + rng.integers(-3, 4), ty + rng.integers(-2, 3)
            cx, cy = min(max(jx, 0), w - 1), min(max(jy, 0), h - 1)
            if depth[cy, cx] > -22 or road[cy, cx] < 16:
                continue
            top = cy < 4 + 56 * grove[cy, cx]
            right = cx > 560 + 90 * grove[cy, cx]
            if top or right:
                spots.append((jy, jx))
    for ty, tx in sorted(spots):
        t = trees[rng.integers(len(trees))]
        out.alpha_composite(t, (max(tx - 16, 0), max(ty - 27, 0))) if tx - 16 + 32 <= w and ty + 15 <= h else None
    for s, at in [(mine(), (452, 62)), (sheep(0), (232, 262)), (sheep(1), (254, 276)), (sheep(0), (22, 292)),
                  (worker(), (128, 226)), (worker(), (396, 196))]:
        out.alpha_composite(s, at)
    return out.convert("RGB")


def stone(size=96):
    """Seamless carved stone for the frame."""
    n = np.zeros((size, size))
    for cell, k in ((24, 0.4), (8, 0.35), (3, 0.25)):
        g = np.random.default_rng(cell).random((size // cell, size // cell))
        im = Image.fromarray((np.tile(g, (3, 3)) * 255).astype(np.uint8)).resize((size * 3,) * 2, Image.Resampling.BICUBIC)
        n += np.asarray(im)[size:2 * size, size:2 * size] / 255 * k
    relief = n - np.roll(n, (1, 1), (0, 1))
    v = 76 + (n - 0.5) * 46 + relief * 170 + (np.random.default_rng(9).random((size, size)) - 0.5) * 10
    rgb = np.clip(v[..., None] * np.array([1.0, 1.0, 1.08]), 0, 255)
    return Image.fromarray((np.round(rgb / 8) * 8).clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    def save(im, name, colors=128):
        if im.mode == "RGB":
            im = im.quantize(colors, dither=Image.Dither.NONE)
        im.save(os.path.join(OUT, name + ".png"), optimize=True)

    for name, im in buildings().items():
        save(im, name)
    m = world()
    save(m, "map")
    save(m.resize((192, 120), Image.Resampling.BOX), "minimap", 64)
    save(stone(), "stone", 32)
