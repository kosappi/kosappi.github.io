"""Draws every picture in img/game from scratch (nothing is taken from a game).

Usage: pip install numpy pillow && python3 _tools/make_art.py
Buildings, trees and creatures are small 3D shapes, ray marched at sprite size.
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

STONE, HIDE, WOOD, DOOR, GOLD, GLOW, LEAF, FUR, SKIN, RED, ROCK, BONE, BARK = range(13)
COLORS = {
    STONE: (112, 100, 96), HIDE: (152, 78, 44), WOOD: (124, 84, 50), DOOR: (28, 18, 16),
    GOLD: (240, 196, 48), GLOW: (150, 255, 70), LEAF: (92, 96, 34), FUR: (96, 66, 48),
    SKIN: (84, 150, 50), RED: (204, 30, 22), ROCK: (124, 100, 82), BONE: (232, 220, 184),
    BARK: (92, 68, 52),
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
    # Hides sewn together in uneven patches
    seam = np.floor(z / 0.42)
    across = x * 0.8 + y + seam * 0.31
    patch = np.mod(np.sin(np.floor(across / 0.6) * 7.3 + seam * 31.7) * 9631.7, 1)
    stitch = (np.mod(z, 0.42) < 0.06) | (np.mod(across, 0.6) < 0.06)
    f = np.where(m == HIDE, np.where(stitch, 0.6, 0.78 + 0.45 * patch), f)
    # Upright logs
    f = np.where(m == WOOD, 0.72 + 0.4 * np.abs(np.sin((x + y) * 13)), f)
    return f


def render(parts, w, h, scale, turn=28, ground=None, seed=0, pitch=48, base_at=0.66):
    """Ray marches parts [(material, distance function)] into an RGBA sprite."""
    a, e = np.radians(turn), np.radians(pitch)
    view = np.array([0, np.cos(e), -np.sin(e)])
    up = np.array([0, np.sin(e), np.cos(e)])
    sx, sy = np.meshgrid((np.arange(w) + 0.5 - w / 2) / scale, (h * base_at - np.arange(h) - 0.5) / scale)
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
    # Flames: hot and yellow at the core, green towards the tips
    lum = np.where(mat == GLOW, 0.72 + 0.5 * noise(h, w, 4, seed + 9) + 0.25 * np.clip(-n @ view, 0, 1), lum)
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


def tusk(base, lean, h, r=0.17):
    """Curved horn: starts at base, bulges along lean and ends pointing up."""
    base, lean = np.array(base, float), np.array(lean, float)
    dots = []
    for t in np.linspace(0, 1, 11):
        out = np.sin(t * 2.3) / np.sin(1.57)
        dots.append((base + np.array([lean[0] * out, lean[1] * out, h * t]), max(r * (1 - t) ** 0.7, 0.03)))
    return (BONE, lambda p: np.min([np.linalg.norm(p - c, axis=-1) - k for c, k in dots], 0))


def spike(x, y, z, r, h, mat=None):
    return (BONE if mat is None else mat, lambda p: cyl(p, (x, y, z), r, h, 0.01))


def skull(x, y, z, k=1.0):
    return [(BONE, lambda p: np.minimum(ball(p, (x, y, z), (0.25 * k, 0.22 * k, 0.24 * k)),
                                        box(p, (x, y - 0.06 * k, z - 0.24 * k), (0.26 * k, 0.24 * k, 0.2 * k)))),
            (DOOR, lambda p: np.minimum(ball(p, (x - 0.1 * k, y - 0.2 * k, z), 0.08 * k),
                                        ball(p, (x + 0.1 * k, y - 0.2 * k, z), 0.08 * k))),
            tusk((x - 0.2 * k, y, z + 0.08), (-0.26 * k, 0), 0.5 * k, 0.09 * k),
            tusk((x + 0.2 * k, y, z + 0.08), (0.26 * k, 0), 0.5 * k, 0.09 * k)]


def banner(x, y, h):
    return [(BARK, lambda p: cyl(p, (x, y, 0), 0.06, h)),
            (RED, lambda p: box(p, (x + 0.3, y, h - 0.45), (0.54, 0.07, 0.66))),
            spike(x, y, h, 0.09, 0.3)]


def buildings():
    # Great hall: a round lodge of hides held by giant tusks
    hall = [(WOOD, lambda p: cyl(p, (0, 0.2, 0), 1.62, 1.0, 1.5)),
            (RED, lambda p: cyl(p, (0, 0.2, 0.92), 1.72, 0.2)),
            (HIDE, lambda p: cyl(p, (0, 0.2, 1.05), 1.82, 1.25, 0.62)),
            (DOOR, lambda p: cyl(p, (0, 0.2, 2.26), 0.5, 0.12)),
            (HIDE, lambda p: cyl(p, (0, 0.2, 2.42), 0.86, 0.72, 0.02)),
            (WOOD, lambda p: box(p, (0, -1.42, 0.5), (1.15, 0.7, 1.0))),
            (HIDE, lambda p: gable(p, (0, -1.4, 1.0), 1.5, 0.95, 0.62)),
            (DOOR, lambda p: box(p, (0, -1.74, 0.4), (0.62, 0.14, 0.8)))]
    hall += skull(0, -1.92, 1.32, 1.15)
    for ang in (-160, -118, -62, -20, 40, 140):
        c, n = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        hall.append(tusk((c * 1.66, 0.2 + n * 1.66, 0.1), (c * 0.5, n * 0.5), 2.0, 0.2))
    hall += banner(-1.75, -1.5, 1.9)

    # School: a long war lodge of logs, with a watchtower
    school = [(WOOD, lambda p: box(p, (0.4, 0.3, 0.55), (1.8, 3.0, 1.1))),
              (HIDE, lambda p: gable(p, (0.4, 0.3, 1.0), 2.5, 3.3, 1.45)),
              (DOOR, lambda p: box(p, (0.4, -1.2, 0.42), (0.62, 0.14, 0.84))),
              (BARK, lambda p: np.min([cyl(p, (-1.25 + i * 0.7, -1.35 + j * 0.7, 0), 0.09, 2.3) for i in (0, 1) for j in (0, 1)], 0)),
              (WOOD, lambda p: box(p, (-0.9, -1.0, 2.3), (1.1, 1.1, 0.5))),
              (RED, lambda p: box(p, (-0.9, -1.57, 2.2), (0.5, 0.06, 0.8))),
              (HIDE, lambda p: cyl(p, (-0.9, -1.0, 2.75), 0.92, 1.0, 0.02))]
    school += skull(0.4, -1.42, 1.6, 1.1)
    for x, y in ((-1.4, -1.5), (-0.4, -1.5), (-1.4, -0.5), (-0.4, -0.5)):
        school.append(spike(x, y, 2.4, 0.1, 0.6))
    for y in (-0.7, 0.3, 1.3):
        school += [tusk((0.5, y, 2.35), (0.22, 0), 0.75, 0.13), tusk((0.3, y, 2.35), (-0.22, 0), 0.75, 0.13)]

    # Research: a jagged rock altar with fel fire
    lab = [(STONE, lambda p: cyl(p, (0, 0, 0), 1.35, 0.5, 1.2)),
           (STONE, lambda p: cyl(p, (0, 0, 0.4), 0.95, 2.3, 0.6)),
           (RED, lambda p: cyl(p, (0, 0, 1.55), 0.84, 0.18)),
           (STONE, lambda p: cyl(p, (0, 0, 2.6), 0.62, 0.45, 0.98)),
           (BARK, lambda p: cyl(p, (0, 0, 3.0), 0.8, 0.08)),
           (GLOW, lambda p: np.min([cyl(p, (x, y, 3.0), k, t, 0.02) for x, y, k, t in
                                    ((0, 0, 0.36, 1.5), (-0.36, -0.1, 0.25, 0.95), (0.36, -0.05, 0.27, 1.1),
                                     (0.08, -0.38, 0.24, 0.75), (-0.1, 0.36, 0.24, 1.0))], 0)),
           (DOOR, lambda p: box(p, (0, -1.0, 0.75), (0.56, 0.5, 0.9))),
           (GLOW, lambda p: ball(p, (0, -1.27, 0.62), (0.16, 0.08, 0.24)))]
    lab += skull(0, -0.88, 2.0, 1.2)
    for ang in (-150, -90, -30, 30, 90, 150):
        c, n = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        lab.append(tusk((c * 0.85, n * 0.85, 2.75), (c * 0.38, n * 0.38), 1.15, 0.15))
    for ang in (-155, -25, 25, 155):
        c, n = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        lab.append(spike(c * 1.6, n * 1.6, 0, 0.3, 1.5, STONE))
    return {"works": render(hall, 112, 112, 20, 14, (2.5, 2.4), 1, base_at=0.58),
            "education": render(school, 112, 112, 20, 28, (2.2, 2.5), 2),
            "research": render(lab, 112, 112, 20, 14, (2.3, 2.2), 3)}


def tree(seed):
    r = np.random.default_rng(seed)
    if seed % 5 > 2:
        # Dead tree with bare branches
        parts = [(BARK, lambda p: cyl(p, (0, 0, 0), 0.17, 2.0, 0.04))]
        for i in range(5):
            a, z = i * 2.4 + r.uniform(0, 1), 0.7 + i * 0.24
            parts.append((BARK, tusk((0, 0, z), (np.cos(a) * 0.55, np.sin(a) * 0.55), 0.55, 0.09)[1]))
        return render(parts, 32, 42, 12.5, 0, None, seed)
    parts = [(BARK, lambda p: cyl(p, (0, 0, 0), 0.14, 0.7))]
    for i in range(4):
        rad, z = 0.76 - i * 0.17, 0.42 + i * 0.5
        x, y = r.uniform(-0.09, 0.09, 2)
        parts.append((LEAF, lambda p, rad=rad, z=z, x=x, y=y: cyl(p, (x, y, z), rad, 0.8, 0.03)))
    return render(parts, 32, 42, 12.5, seed * 20, None, seed)


def boar(flip):
    s = render([(FUR, lambda p: ball(p, (0, 0, 0.5), (0.66, 0.36, 0.38))),
                (BARK, lambda p: ball(p, (-0.68, -0.05, 0.46), (0.28, 0.2, 0.22))),
                (BONE, lambda p: np.minimum(ball(p, (-0.84, -0.24, 0.5), 0.09), ball(p, (-0.84, 0.16, 0.5), 0.09))),
                (DOOR, lambda p: np.minimum(cyl(p, (-0.3, -0.15, 0), 0.08, 0.3), cyl(p, (0.3, -0.15, 0), 0.08, 0.3)))],
               24, 20, 12, 15, None, 7)
    return s.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else s


def worker():
    return render([(FUR, lambda p: cyl(p, (0, 0, 0.3), 0.27, 0.4, 0.26)),
                   (SKIN, lambda p: ball(p, (0, 0, 0.8), (0.38, 0.25, 0.26))),
                   (SKIN, lambda p: ball(p, (0, -0.1, 1.14), 0.21)),
                   (SKIN, lambda p: np.minimum(cyl(p, (-0.38, -0.05, 0.35), 0.1, 0.5), cyl(p, (0.38, -0.05, 0.35), 0.1, 0.5))),
                   (DOOR, lambda p: ball(p, (0, 0.02, 1.32), (0.12, 0.12, 0.1))),
                   (DOOR, lambda p: np.minimum(cyl(p, (-0.14, 0, 0), 0.11, 0.35), cyl(p, (0.14, 0, 0), 0.11, 0.35))),
                   (BARK, lambda p: cyl(p, (0.46, -0.16, 0.2), 0.05, 1.1)),
                   (STONE, lambda p: box(p, (0.52, -0.16, 1.2), (0.4, 0.1, 0.24)))], 26, 28, 15, 10, None, 8)


def tusk_ornament():
    """Horn for the panel titles. It curves to the right."""
    im = render([tusk((-0.5, 0, 0), (0.95, 0), 2.1, 0.34),
                 (RED, lambda p: cyl(p, (-0.42, 0, -0.1), 0.42, 0.34))], 26, 26, 11, 0, None, 5, 12, 0.85)
    im.putalpha(im.getchannel("A").point(lambda a: 255 if a == 255 else 0))  # no ground shadow
    return im.crop((0, 0, 26, 24))


def spikes():
    """Strip of bone spikes that repeats sideways."""
    im = Image.new("RGBA", (32, 11))
    px = im.load()
    for x0, top in ((0, 1), (11, 4), (21, 2)):
        half = 5
        for y in range(top, 11):
            r = (y - top) / (11 - top) * half
            for x in range(-half, half + 1):
                if abs(x) <= r:
                    c = (60, 44, 30) if abs(x) > r - 1 else (240, 230, 198) if x < 0 else (188, 168, 126)
                    px[(x0 + half + x) % 32, y] = c + (255,)
    return im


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

    grass = np.array([[66, 62, 26], [76, 72, 30], [86, 80, 34], [98, 90, 42]])
    tone = np.clip((big * 0.35 + mid * 0.35 + fine * 0.3 + (speck - 0.5) * 0.35) * 6 - 1.1, 0, 3).astype(int)
    img = grass[tone].astype(float)
    earth = np.array([[86, 50, 32], [100, 60, 38], [114, 70, 44], [130, 84, 54]])
    etone = np.clip((mid * 0.4 + fine * 0.4 + speck * 0.35) * 5 - 0.9, 0, 3).astype(int)

    # Trodden road between the buildings, and a few bare patches
    road = np.abs(y - (218 + 34 * np.sin(x / 62) + (mid - 0.5) * 26)) - 10
    bare = (road + (fine - 0.5) * 14 < 0) | (big * 0.6 + mid * 0.4 > 0.64)
    img = np.where(bare[..., None], earth[etone], img)

    # Sea along the bottom
    coast = 345 + 26 * np.sin(x / 85 + 0.6) + 14 * np.sin(x / 31) + (mid - 0.5) * 30 - np.maximum(0, x - 520) * 0.25
    depth = y - coast + (fine - 0.5) * 9
    img = np.where((depth > -13)[..., None], earth[etone] * 0.96, img)
    img = np.where((depth > -3)[..., None], earth[etone] * 0.55, img)
    sea = np.array([[16, 42, 44], [20, 50, 50], [26, 60, 56], [58, 98, 78]])
    wave = noise(h, w * 1, 5, 11) * 0.6 + noise(h, w, 18, 12) * 0.5 + (speck - 0.5) * 0.12
    img = np.where((depth > 1)[..., None], sea[np.clip(wave * 5 - 1.2, 0, 3).astype(int)], img)
    img = np.where(((depth > 1) & (depth < 4))[..., None], np.array([136, 156, 116]), img)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")

    # Forest: dense at the top, on the far right and in a few groves
    trees = [tree(i) for i in (0, 1, 2, 5, 6, 3, 4)]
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
    for s, at in [(mine(), (452, 62)), (boar(0), (232, 262)), (boar(1), (254, 276)), (boar(0), (22, 292)),
                  (worker(), (128, 226)), (worker(), (396, 196))]:
        out.alpha_composite(s, at)
    return out.convert("RGB")


def stone(size=96):
    """Seamless rough rock for the frame."""
    n = np.zeros((size, size))
    for cell, k in ((24, 0.4), (8, 0.35), (3, 0.25)):
        g = np.random.default_rng(cell).random((size // cell, size // cell))
        im = Image.fromarray((np.tile(g, (3, 3)) * 255).astype(np.uint8)).resize((size * 3,) * 2, Image.Resampling.BICUBIC)
        n += np.asarray(im)[size:2 * size, size:2 * size] / 255 * k
    relief = n - np.roll(n, (1, 1), (0, 1))
    v = 76 + (n - 0.5) * 46 + relief * 170 + (np.random.default_rng(9).random((size, size)) - 0.5) * 10
    rgb = np.clip(v[..., None] * np.array([1.06, 0.8, 0.62]), 0, 255)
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
    save(tusk_ornament(), "tusk")
    save(spikes(), "spikes")
