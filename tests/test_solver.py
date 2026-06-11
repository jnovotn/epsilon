"""End-to-end test: render a synthetic starfield with a known camera
orientation, solve it, and check the recovered orientation, the reported
uncertainties, and the annotations."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts')))

from app.solver import PlateSolver  # noqa: E402
from make_synthetic import render, load_stars  # noqa: E402


@pytest.fixture(scope='module')
def solver():
    return PlateSolver()


@pytest.fixture(scope='module')
def stars():
    return load_stars()


CASES = [
    # ra, dec, roll, fov
    (84.0, 2.0, 15.0, 40.0),      # Orion
    (183.0, 57.0, 320.0, 35.0),   # Ursa Major
    (195.0, -60.0, 200.0, 45.0),  # Crux / Carina
    (310.0, 40.0, 80.0, 25.0),    # Cygnus
]


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


@pytest.mark.parametrize('ra,dec,roll,fov', CASES)
def test_solve_recovers_orientation(solver, stars, ra, dec, roll, fov):
    img = render(ra, dec, roll, fov, stars=stars, seed=42)
    res = solver.solve(img)
    assert res['solved'], res.get('error')

    o = res['orientation']
    # Pointing: angular separation between true and solved boresight
    sep = math.degrees(math.acos(min(1.0,
        math.sin(math.radians(dec)) * math.sin(math.radians(o['dec'])) +
        math.cos(math.radians(dec)) * math.cos(math.radians(o['dec'])) *
        math.cos(math.radians(ra - o['ra'])))))
    assert sep < 0.05, f'boresight off by {sep:.4f} deg'
    assert ang_diff(roll, o['roll']) < 0.2, f"roll {o['roll']} vs {roll}"
    assert abs(fov - o['fov']) < 0.2, f"fov {o['fov']} vs {fov}"

    # Uncertainties must be present, positive, and plausibly small
    for key in ('sigma_ra', 'sigma_dec', 'sigma_roll', 'sigma_fov'):
        assert o[key] > 0
    assert o['sigma_dec'] < 0.05
    assert o['sigma_pointing_arcsec'] < 120

    # Reported uncertainty should bracket the actual error within ~5 sigma
    assert ang_diff(roll, o['roll']) < max(5 * o['sigma_roll'], 0.1)
    assert abs(dec - o['dec']) < max(5 * o['sigma_dec'], 0.02)

    q = res['quality']
    assert q['n_matched'] >= 5
    assert q['rmse_arcsec'] < 300
    assert q['false_match_prob'] < 1e-4

    ann = res['annotations']
    assert ann['constellation']
    assert len(ann['stars']) > 5
    assert len(ann['grid']) > 2


def test_orion_identifies_stars(solver, stars):
    img = render(84.0, 2.0, 15.0, 40.0, stars=stars, seed=1)
    res = solver.solve(img)
    assert res['solved']
    names = {s['label'] for s in res['annotations']['stars']}
    assert {'Betelgeuse', 'Rigel'} <= names
    assert res['annotations']['constellation'] == 'Orion'
    # DSOs: Orion nebula M42 should be in the field
    desigs = {d['desig'] for d in res['annotations']['dsos']}
    assert 'M42' in desigs


def test_too_few_stars(solver):
    from PIL import Image
    import numpy as np
    img = Image.fromarray(np.full((400, 600), 10, dtype='uint8'), mode='L')
    res = solver.solve(img)
    assert not res['solved']
    assert 'error' in res


def test_fov_hint(solver, stars):
    img = render(310.0, 40.0, 80.0, 25.0, stars=stars, seed=7)
    res = solver.solve(img, fov_estimate=25.0, fov_max_error=5.0)
    assert res['solved']
    assert abs(res['orientation']['fov'] - 25.0) < 0.3
