# ε Epsilon — Starfield Plate Solver

Upload (or paste) a photo of the night sky and Epsilon will identify the
stars and deep-sky objects in it and report the **orientation of the camera**
that took it — right ascension, declination, roll, and field of view — together
with the **1σ uncertainty** of every quantity.

![Annotated Orion example](docs/screenshot.png)

## Features

- **Lost-in-space plate solving** — no hints required. Star centroids are
  extracted from the image and matched against geometric hashes of 4-star
  patterns from the Hipparcos catalog using
  [tetra3 / cedar-solve](https://github.com/smroid/cedar-solve).
- **Web UI** — drag-and-drop, file picker, or paste an image straight from the
  clipboard. Bundled synthetic example fields (Orion, Big Dipper, Crux–Carina)
  let you try it without an image at hand.
- **Visualization** — the solved image is annotated with the matched stars,
  named stars (proper names / Bayer designations), Messier & bright NGC/IC
  objects, an RA/Dec coordinate grid, and a north/east compass. Layers are
  individually toggleable.
- **Object identification** — every matched star is listed with its name,
  HIP number, and magnitude; deep-sky objects in the field are listed with
  type and magnitude; the constellation at the field center is reported.
- **Uncertainty estimation** — after tetra3 finds the match, the orientation
  is re-fit by Gauss–Newton least squares over *all* matched stars
  (rotation + focal length, gnomonic camera model). The covariance of that
  fit — scaled by the post-fit pixel residuals — is propagated numerically to
  1σ uncertainties on RA, Dec, roll, FOV and total cross-boresight pointing.
  The per-star residual RMS and tetra3's false-match probability are also
  reported.

## Quick start

```bash
./scripts/setup.sh          # pip install dependencies (see requirements.txt)
uvicorn app.main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

Everything needed at runtime (pattern database, star/DSO catalogs) is
committed in `data/`, so no downloads are required.

## How it works

1. **Centroid extraction** — `tetra3.get_centroids_from_image` performs
   background subtraction, thresholding, and sub-pixel centroiding.
2. **Pattern matching** — 4-star patterns are hashed by their sorted edge-ratio
   tuples and looked up in a pre-built index of the sky (a "geometric hash",
   the same idea Astrometry.net uses). A candidate match is verified against
   all detected stars and accepted only if its false-positive probability is
   below 10⁻⁴ (typically it is below 10⁻⁵⁰).
3. **Refinement & uncertainty** — with N matched star pairs (image position ↔
   catalog direction), the camera rotation matrix and focal length are refined
   by least squares (Wahba's problem via SVD for the initial rotation, then
   Gauss–Newton in pixel space). The measurement noise σ_px is estimated from
   the residuals with 2N−4 degrees of freedom, giving the 4×4 covariance
   σ²(JᵀJ)⁻¹, which is propagated to (RA, Dec, roll, FOV) by numerical
   Jacobian. On clean wide-field images the pointing is typically good to a
   few arcseconds (1σ).
4. **Annotation** — the solved orientation projects the bright-star and DSO
   catalogs back into pixel coordinates for the overlay, the RA/Dec grid, and
   the compass. The constellation at the field center is determined by a vote
   among the nearest catalog stars.

### Conventions

- **Roll** is the position angle of celestial north in the image, measured
  counter-clockwise (as seen on screen) from "image up".
- **FOV** is the horizontal field of view; the camera model is an ideal
  pinhole (gnomonic projection). Lens distortion is not fitted, which is the
  dominant error term on wide-angle lenses — the residual RMS in the report
  reflects this honestly.

## Coverage and limits

The committed pattern database is built for fields of view of roughly
**14°–75°** (phone, DSLR and most lens setups) using stars to about
magnitude 7. Narrow telescope fields need a deeper database — see below.

## API

```
POST /api/solve            multipart form: image=<file>,
                           fov_estimate=<deg, optional>, fov_max_error=<deg, optional>
GET  /api/health
```

The JSON response contains `orientation` (ra/dec/roll/fov + sigmas),
`quality` (matches, residuals, false-match probability), `matched_stars`,
and `annotations` (named stars, DSOs, grid polylines, compass, constellation)
in solver-image pixel coordinates (`scale` maps them back to the original).

## Rebuilding the data (optional)

```bash
# 1. Get the HYG database (https://github.com/astronexus/HYG-Database)
python3 scripts/prepare_data.py --hyg hygdata_v41.csv --dso dso.csv
# 2. Build the tetra3 pattern database (choose your FOV range)
python3 scripts/build_database.py --min-fov 14 --max-fov 70
# 3. Regenerate the bundled example images
python3 scripts/make_synthetic.py
```

## Tests

```bash
python3 -m pytest tests/
```

The end-to-end tests render synthetic starfields with known orientations
directly from the catalog, solve them, and assert that the recovered
orientation is correct and consistent with the reported uncertainties.

## Data credits

- Star and DSO catalogs derived from the
  [HYG database](https://github.com/astronexus/HYG-Database) (CC BY-SA 4.0),
  itself derived from Hipparcos, Yale BSC, and Gliese.
- Plate solving by [cedar-solve](https://github.com/smroid/cedar-solve),
  a maintained fork of [ESA tetra3](https://github.com/esa/tetra3)
  (Apache 2.0).
