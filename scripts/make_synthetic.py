#!/usr/bin/env python3
"""Render synthetic starfield images from the catalog.

Used by the test suite (ground truth check) and to generate the example
images shipped with the web UI.

The camera model matches app/solver.py: pinhole projection, x right,
y down, z out the boresight; roll is the position angle of celestial
north measured counter-clockwise from image up.
"""
import argparse
import csv
import math
import os

import numpy as np
from PIL import Image

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))


def load_stars(path=os.path.join(DATA_DIR, 'stars.csv')):
    ras, decs, mags = [], [], []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            ras.append(float(row['ra']))
            decs.append(float(row['dec']))
            mags.append(float(row['mag']))
    return np.array(ras), np.array(decs), np.array(mags)


def camera_matrix(ra_deg, dec_deg, roll_deg):
    """Rotation matrix R: equatorial -> camera, matching app/solver.py.

    Camera frame: x right, y down, z out the boresight. Roll is the
    position angle of celestial north in the image, CCW (on screen) from
    image up. With roll = theta this requires
        R @ north = (-sin t, -cos t, 0)
        R @ east  = (-cos t,  sin t, 0)   (east x north = boresight)
        R @ b     = (0, 0, 1)
    (when north is up, east appears to the LEFT, as on sky charts).
    """
    ra, dec, roll = (math.radians(x) for x in (ra_deg, dec_deg, roll_deg))
    b = np.array([math.cos(dec) * math.cos(ra),
                  math.cos(dec) * math.sin(ra),
                  math.sin(dec)])
    north = np.array([-math.sin(dec) * math.cos(ra),
                      -math.sin(dec) * math.sin(ra),
                      math.cos(dec)])
    east = np.cross(np.array([0.0, 0.0, 1.0]), b)
    east /= np.linalg.norm(east)
    c, s = math.cos(roll), math.sin(roll)
    A = np.stack([east, north, b])          # equatorial -> (e, n, b) components
    C = np.array([[-c, -s, 0.0],            # images of e, n, b in camera frame
                  [s, -c, 0.0],
                  [0.0, 0.0, 1.0]])
    return C @ A


def render(ra, dec, roll, fov_deg, width=1000, height=750, mag_limit=6.5,
           noise=4.0, seed=0, stars=None):
    if stars is None:
        stars = load_stars()
    ras, decs, mags = stars
    sel = mags <= mag_limit
    ras, decs, mags = ras[sel], decs[sel], mags[sel]

    R = camera_matrix(ra, dec, roll)
    v = np.stack([np.cos(np.radians(decs)) * np.cos(np.radians(ras)),
                  np.cos(np.radians(decs)) * np.sin(np.radians(ras)),
                  np.sin(np.radians(decs))], axis=1)
    w = v @ R.T
    f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    vis = w[:, 2] > 0.05
    x = width / 2 + f * w[vis, 0] / w[vis, 2]
    y = height / 2 + f * w[vis, 1] / w[vis, 2]
    m = mags[vis]
    inb = (x > -5) & (x < width + 5) & (y > -5) & (y < height + 5)
    x, y, m = x[inb], y[inb], m[inb]

    # Projection above yields "physical" coordinates (origin at the top-left
    # corner, pixel centers at index+0.5) matching tetra3's centroid
    # convention; shift by 0.5 to get array-index PSF centers.
    x = x - 0.5
    y = y - 0.5

    rng = np.random.default_rng(seed)
    img = np.zeros((height, width), dtype=float)
    yy, xx = np.mgrid[0:7, 0:7].astype(float)
    sigma_psf = 1.1
    for xi, yi, mi in zip(x, y, m):
        flux = 8000.0 * 10 ** (-0.4 * (mi - 1.0))
        flux = min(flux, 60000)
        x0, y0 = int(round(xi)) - 3, int(round(yi)) - 3
        psf = np.exp(-(((xx + x0 - xi) ** 2 + (yy + y0 - yi) ** 2)
                       / (2 * sigma_psf ** 2)))
        psf *= flux / psf.sum()
        ys, xs = slice(max(0, y0), min(height, y0 + 7)), slice(max(0, x0), min(width, x0 + 7))
        pys, pxs = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
        if ys.start < ys.stop and xs.start < xs.stop:
            img[ys, xs] += psf[pys, pxs]
    img += rng.normal(12.0, noise, img.shape)
    img = np.clip(img, 0, 255)
    return Image.fromarray(img.astype(np.uint8), mode='L')


EXAMPLES = [
    # name, ra, dec, roll, fov
    ('orion', 84.0, 2.0, 15.0, 40.0),
    ('big-dipper', 183.0, 57.0, 320.0, 35.0),
    ('crux-carina', 195.0, -60.0, 200.0, 45.0),
]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir',
                    default=os.path.join(os.path.dirname(__file__), '..', 'web', 'examples'))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    stars = load_stars()
    for name, ra, dec, roll, fov in EXAMPLES:
        img = render(ra, dec, roll, fov, stars=stars, seed=hash(name) % 2**31)
        path = os.path.join(args.outdir, f'{name}.png')
        img.save(path)
        print(f'{path}: ra={ra} dec={dec} roll={roll} fov={fov}')
