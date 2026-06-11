#!/usr/bin/env python3
"""Build the tetra3 pattern database from data/stars.csv.

tetra3 (cedar-solve) loads star catalogs in the Hipparcos `hip_main.dat`
pipe-delimited format, so we synthesize one from our compact CSV and point
the generator at it. The resulting database is saved to data/pattern_db.npz.

The FOV range below targets typical camera/phone/DSLR sky photos
(~15-75 degrees horizontal field of view).
"""
import argparse
import csv
import os
import tempfile

import tetra3

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))


def write_hip_format(stars_csv, out_path):
    """Write the minimal hip_main.dat-format file tetra3's loader expects.

    tetra3 reads pipe-delimited fields: [1]=HIP, [5]=Vmag, [8]=RAdeg,
    [9]=DEdeg, [12]=pmRA (mas/yr, *cos(dec)), [13]=pmDE (mas/yr).
    """
    n = 0
    with open(stars_csv, newline='') as fin, open(out_path, 'w') as fout:
        for row in csv.DictReader(fin):
            fields = [' '] * 14
            fields[1] = row['hip']
            fields[5] = row['mag']
            fields[8] = row['ra']
            fields[9] = row['dec']
            fields[12] = row['pmra']
            fields[13] = row['pmdec']
            fout.write('|'.join(fields) + '\n')
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-fov', type=float, default=70)
    ap.add_argument('--min-fov', type=float, default=14)
    ap.add_argument('--stars', default=os.path.join(DATA_DIR, 'stars.csv'))
    ap.add_argument('--out', default=os.path.join(DATA_DIR, 'pattern_db.npz'))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        cat = os.path.join(tmp, 'hip_main.dat')
        n = write_hip_format(args.stars, cat)
        print(f'synthesized hip_main-format catalog with {n} stars')
        t3 = tetra3.Tetra3(load_database=None)
        t3.generate_database(
            max_fov=args.max_fov,
            min_fov=args.min_fov,
            star_catalog=cat,
            save_as=args.out,
        )
    print(f'database saved -> {args.out} '
          f'({os.path.getsize(args.out)/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
