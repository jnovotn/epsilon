#!/usr/bin/env python3
"""Prepare compact star/DSO catalogs from the HYG database.

Inputs (download separately, see README):
  - hygdata_v41.csv  (https://github.com/astronexus/HYG-Database)
  - dso.csv          (same repository, misc/dso.csv)

Outputs (committed to this repository):
  - data/stars.csv : stars to mag 7.5 with a Hipparcos ID. Used both to
    synthesize a hip_main-format catalog for tetra3 database generation and
    for annotating solved images (names, Bayer designations, constellation).
  - data/dso.csv   : bright deep-sky objects (all Messier + named/bright NGC/IC).
"""
import argparse
import csv
import os

GREEK = {
    'alp': 'α', 'bet': 'β', 'gam': 'γ', 'del': 'δ', 'eps': 'ε', 'zet': 'ζ',
    'eta': 'η', 'the': 'θ', 'iot': 'ι', 'kap': 'κ', 'lam': 'λ', 'mu': 'μ',
    'nu': 'ν', 'xi': 'ξ', 'omi': 'ο', 'pi': 'π', 'rho': 'ρ', 'sig': 'σ',
    'tau': 'τ', 'ups': 'υ', 'phi': 'φ', 'chi': 'χ', 'psi': 'ψ', 'ome': 'ω',
}


def bayer_pretty(bayer):
    """'Alp' -> 'α', 'Alp-2' -> 'α²'."""
    if not bayer:
        return ''
    sup = {'1': '¹', '2': '²', '3': '³'}
    base, _, num = bayer.partition('-')
    g = GREEK.get(base.lower().rstrip('0123456789'), bayer)
    return g + sup.get(num, num)


def prepare_stars(hyg_path, out_path, mag_limit=7.5):
    rows_out = []
    with open(hyg_path, newline='') as f:
        for row in csv.DictReader(f):
            if not row['hip']:
                continue
            try:
                mag = float(row['mag'])
                ra_deg = float(row['ra']) * 15.0  # HYG stores RA in hours
                dec_deg = float(row['dec'])
            except ValueError:
                continue
            if mag > mag_limit:
                continue
            pmra = row['pmra'] or '0'    # mas/yr, includes cos(dec) factor
            pmdec = row['pmdec'] or '0'  # mas/yr
            rows_out.append({
                'hip': row['hip'],
                'ra': f'{ra_deg:.6f}',
                'dec': f'{dec_deg:.6f}',
                'mag': f'{mag:.2f}',
                'pmra': pmra,
                'pmdec': pmdec,
                'proper': row['proper'],
                'bayer': bayer_pretty(row['bayer']),
                'flam': row['flam'],
                'con': row['con'],
            })
    rows_out.sort(key=lambda r: float(r['mag']))
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f'wrote {len(rows_out)} stars -> {out_path}')


def prepare_dsos(dso_path, out_path, mag_limit=9.0):
    rows_out = []
    with open(dso_path, newline='') as f:
        for row in csv.DictReader(f):
            cat1, id1 = row['cat1'], row['id1']
            cat2, id2 = row['cat2'], row['id2']
            messier = id1 if cat1 == 'M' else (id2 if cat2 == 'M' else '')
            try:
                mag = float(row['mag']) if row['mag'] else 99.0
            except ValueError:
                mag = 99.0
            named = bool(row['name'])
            if not messier and not (mag <= mag_limit and (named or cat1 in ('NGC', 'IC'))):
                continue
            if not messier and mag > mag_limit:
                continue
            try:
                ra_deg = float(row['ra']) * 15.0  # hours -> degrees
                dec_deg = float(row['dec'])
            except ValueError:
                continue
            if messier:
                desig = f'M{messier}'
            elif cat1 and id1:
                desig = f'{cat1} {id1}'
            else:
                desig = row['name']
            label = row['name'] or desig
            rows_out.append({
                'desig': desig,
                'name': label,
                'type': row['type'],
                'con': row['const'],
                'mag': f'{mag:.1f}' if mag < 90 else '',
                'ra': f'{ra_deg:.5f}',
                'dec': f'{dec_deg:.5f}',
                'size_arcmin': row['r1'],
            })
    # de-duplicate by designation, keep brightest entry
    seen = {}
    for r in rows_out:
        k = r['desig']
        if k not in seen or (r['mag'] and seen[k]['mag'] and float(r['mag']) < float(seen[k]['mag'])):
            seen[k] = r
    rows_out = sorted(seen.values(), key=lambda r: float(r['mag']) if r['mag'] else 99)
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f'wrote {len(rows_out)} DSOs -> {out_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyg', required=True, help='path to hygdata_v41.csv')
    ap.add_argument('--dso', required=True, help='path to HYG misc/dso.csv')
    ap.add_argument('--outdir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    prepare_stars(args.hyg, os.path.join(args.outdir, 'stars.csv'))
    prepare_dsos(args.dso, os.path.join(args.outdir, 'dso.csv'))
