"""Synthetic stroke-drawn digits, rendered the way the UCI digits were made:
a digit is fitted into a 32x32 bitmap and every 4x4 block is summed (0..16).

Used as extra training data so the CNN has seen open-top 4s, 7s with a bar,
1s with a base and other styles people actually draw on a phone. Evaluation
still happens on the untouched UCI test split."""
import numpy as np

T = 2 * np.pi


def arc(cx, cy, rx, ry, a0, a1, n=20):
    a = np.linspace(a0, a1, n + 1)
    return [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in a]


# several styles per digit. Note: the open-4 style "4d" used by the web check is NOT in here.
TEMPLATES = {
    0: [[arc(.5, .5, .32, .45, 0, T)], [arc(.5, .5, .27, .46, 0.3, T + 0.1)]],
    1: [[[(.35, .2), (.55, .05), (.55, .95)]], [[(.5, .05), (.5, .95)]],
        [[(.35, .2), (.55, .05), (.55, .95)], [(.3, .95), (.8, .95)]]],
    2: [[[(.2, .25), (.35, .08), (.65, .08), (.8, .25), (.75, .45), (.2, .95), (.85, .95)]],
        [[(.2, .3), (.4, .08), (.7, .12), (.75, .4), (.2, .95), (.85, .95)]]],
    3: [[[(.2, .1), (.8, .1), (.5, .45), (.8, .65), (.7, .9), (.2, .9)]],
        [arc(.5, .28, .28, .2, -T * .4, T * .25), arc(.5, .7, .3, .24, -T * .25, T * .4)]],
    4: [[[(.7, .05), (.15, .65), (.9, .65)], [(.7, .05), (.7, .95)]],
        [[(.3, .05), (.2, .6), (.8, .6)], [(.75, .05), (.75, .95)]],
        [[(.25, .05), (.2, .55), (.7, .55)], [(.7, .05), (.7, .95)]],
        [[(.2, .05), (.3, .5), (.75, .55)], [(.8, .1), (.78, .95)]],
        [[(.6, .05), (.1, .65), (.9, .65)], [(.65, .3), (.65, .95)]]],
    5: [[[(.8, .08), (.25, .08), (.2, .45), (.6, .4), (.8, .6), (.7, .9), (.2, .9)]],
        [[(.85, .1), (.3, .1), (.25, .45)], arc(.5, .68, .3, .26, -T * .3, T * .4)]],
    6: [[[(.7, .08), (.3, .4), (.2, .7), (.4, .95), (.75, .8), (.6, .55), (.25, .6)]],
        [arc(.5, .68, .3, .27, 0, T), [(.7, .08), (.3, .4), (.2, .68)]]],
    7: [[[(.15, .1), (.85, .1), (.4, .95)]], [[(.15, .1), (.85, .1), (.4, .95)], [(.3, .55), (.7, .55)]],
        [[(.15, .1), (.85, .1), (.35, .95)]]],
    8: [[arc(.5, .27, .25, .22, 0, T), arc(.5, .72, .3, .25, 0, T)],
        [[(.3, .15), (.7, .15), (.5, .5), (.75, .85), (.25, .85), (.5, .5), (.3, .15)]]],
    9: [[arc(.5, .3, .28, .25, 0, T), [(.78, .3), (.7, .95)]],
        [arc(.5, .3, .28, .25, 0, T), [(.77, .3), (.77, .95)]],
        [arc(.5, .3, .28, .25, 0, T), [(.77, .3), (.72, .7), (.4, .95)]]],
}

_ys, _xs = np.mgrid[0:32, 0:32]
_cx, _cy = _xs.ravel() + 0.5, _ys.ravel() + 0.5


def render(strokes, rng):
    """One jittered, transformed copy of a template -> (8, 8) float array in 0..1."""
    ang = rng.uniform(-0.17, 0.17)
    shear = rng.uniform(-0.25, 0.25)
    aspect = rng.uniform(0.5, 1.0)
    pts_all = []
    for s in strokes:
        p = np.array(s, dtype=np.float64) + rng.normal(0, 0.025, (len(s), 2))
        p = p - 0.5
        p[:, 0] += shear * p[:, 1]
        c, sn = np.cos(ang), np.sin(ang)
        p = p @ np.array([[c, sn], [-sn, c]])
        p[:, 0] *= aspect
        pts_all.append(p + 0.5)
    allp = np.concatenate(pts_all)
    mn, mx = allp.min(0), allp.max(0)
    span = np.maximum(mx - mn, 1e-6)
    k = 30.0 / span.max()  # longest side -> 30 px of 32, aspect kept
    off = (32 - span * k) / 2
    brush = rng.uniform(2.2, 4.2)
    mask = np.zeros(1024, dtype=bool)
    for p in pts_all:
        q = (p - mn) * k + off
        for a, b in zip(q[:-1], q[1:]):
            d = b - a
            l2 = float(d @ d) or 1.0
            t = np.clip(((_cx - a[0]) * d[0] + (_cy - a[1]) * d[1]) / l2, 0, 1)
            dist = np.hypot(_cx - a[0] - t * d[0], _cy - a[1] - t * d[1])
            mask |= dist <= brush / 2
    return mask.reshape(32, 32).reshape(8, 4, 8, 4).sum((1, 3)) / 16.0


def make(rng, per_template):
    X, y = [], []
    for digit, variants in TEMPLATES.items():
        for strokes in variants:
            for _ in range(per_template):
                X.append(render(strokes, rng))
                y.append(digit)
    return np.array(X, dtype=np.float32)[..., None], np.array(y)
