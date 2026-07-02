"""Plate solving + uncertainty estimation + sky annotation.

Pipeline:
  1. Extract star centroids from the image (tetra3.get_centroids_from_image).
  2. Solve "lost in space" with tetra3 (cedar-solve) against the pattern
     database generated from the Hipparcos/HYG catalog.
  3. Refine the camera orientation by least squares over all matched stars
     (Wahba's problem via SVD) and estimate the covariance of the solution
     (RA, Dec, roll, FOV) from the matched-star residuals.
  4. Annotate: named stars and deep-sky objects in the field, an RA/Dec
     grid, the constellation at the field center, and a north arrow.

Conventions:
  - Pixel coordinates: x right, y down, origin at the top-left corner.
  - Camera frame: +x image right, +y image down, +z out along the boresight.
  - Pinhole (gnomonic) projection with focal length in pixels
    f = (width/2) / tan(FOV/2), FOV measured horizontally.
  - Roll: position angle of celestial north in the image, measured in
    degrees counter-clockwise from "image up".
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np

# cedar-solve 0.5.1 calls np.math.factorial; np.math was removed in NumPy 2.
if not hasattr(np, 'math'):
    np.math = math

import tetra3  # noqa: E402
from PIL import Image  # noqa: E402

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
DB_PATH = os.path.join(DATA_DIR, 'pattern_db.npz')

ARCSEC = math.degrees(1) * 3600  # rad -> arcsec

CONSTELLATION_NAMES = {
    'And': 'Andromeda', 'Ant': 'Antlia', 'Aps': 'Apus', 'Aqr': 'Aquarius',
    'Aql': 'Aquila', 'Ara': 'Ara', 'Ari': 'Aries', 'Aur': 'Auriga',
    'Boo': 'Boötes', 'Cae': 'Caelum', 'Cam': 'Camelopardalis', 'Cnc': 'Cancer',
    'CVn': 'Canes Venatici', 'CMa': 'Canis Major', 'CMi': 'Canis Minor',
    'Cap': 'Capricornus', 'Car': 'Carina', 'Cas': 'Cassiopeia', 'Cen': 'Centaurus',
    'Cep': 'Cepheus', 'Cet': 'Cetus', 'Cha': 'Chamaeleon', 'Cir': 'Circinus',
    'Col': 'Columba', 'Com': 'Coma Berenices', 'CrA': 'Corona Australis',
    'CrB': 'Corona Borealis', 'Crv': 'Corvus', 'Crt': 'Crater', 'Cru': 'Crux',
    'Cyg': 'Cygnus', 'Del': 'Delphinus', 'Dor': 'Dorado', 'Dra': 'Draco',
    'Equ': 'Equuleus', 'Eri': 'Eridanus', 'For': 'Fornax', 'Gem': 'Gemini',
    'Gru': 'Grus', 'Her': 'Hercules', 'Hor': 'Horologium', 'Hya': 'Hydra',
    'Hyi': 'Hydrus', 'Ind': 'Indus', 'Lac': 'Lacerta', 'Leo': 'Leo',
    'LMi': 'Leo Minor', 'Lep': 'Lepus', 'Lib': 'Libra', 'Lup': 'Lupus',
    'Lyn': 'Lynx', 'Lyr': 'Lyra', 'Men': 'Mensa', 'Mic': 'Microscopium',
    'Mon': 'Monoceros', 'Mus': 'Musca', 'Nor': 'Norma', 'Oct': 'Octans',
    'Oph': 'Ophiuchus', 'Ori': 'Orion', 'Pav': 'Pavo', 'Peg': 'Pegasus',
    'Per': 'Perseus', 'Phe': 'Phoenix', 'Pic': 'Pictor', 'Psc': 'Pisces',
    'PsA': 'Piscis Austrinus', 'Pup': 'Puppis', 'Pyx': 'Pyxis', 'Ret': 'Reticulum',
    'Sge': 'Sagitta', 'Sgr': 'Sagittarius', 'Sco': 'Scorpius', 'Scl': 'Sculptor',
    'Sct': 'Scutum', 'Ser': 'Serpens', 'Sex': 'Sextans', 'Tau': 'Taurus',
    'Tel': 'Telescopium', 'Tri': 'Triangulum', 'TrA': 'Triangulum Australe',
    'Tuc': 'Tucana', 'UMa': 'Ursa Major', 'UMi': 'Ursa Minor', 'Vel': 'Vela',
    'Vir': 'Virgo', 'Vol': 'Volans', 'Vul': 'Vulpecula',
}

DSO_TYPES = {
    'Gxy': 'galaxy', 'OC': 'open cluster', 'Gb': 'globular cluster',
    'Nb': 'nebula', 'Pl': 'planetary nebula', 'C+N': 'cluster + nebula',
    'Kt': 'knot', 'DN': 'dark nebula', 'PD': 'plate defect',
    'SNR': 'supernova remnant', 'Ast': 'asterism', '***': 'triple star',
    'D*': 'double star', '*': 'star',
}


def radec_to_vec(ra_deg, dec_deg):
    """Unit vector(s) in equatorial frame from RA/Dec in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    return np.stack([np.cos(dec) * np.cos(ra),
                     np.cos(dec) * np.sin(ra),
                     np.sin(dec)], axis=-1)


def vec_to_radec(v):
    v = np.asarray(v, dtype=float)
    ra = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(v[..., 2] / np.linalg.norm(v, axis=-1), -1, 1)))
    return ra, dec


@dataclass
class Catalog:
    """Bright-star + DSO annotation catalog held in memory."""
    star_hip: np.ndarray = field(default=None)
    star_vec: np.ndarray = field(default=None)
    star_mag: np.ndarray = field(default=None)
    star_label: list = field(default=None)
    star_con: list = field(default=None)
    dso: list = field(default=None)

    @classmethod
    def load(cls, data_dir=DATA_DIR):
        hips, ras, decs, mags, labels, cons = [], [], [], [], [], []
        with open(os.path.join(data_dir, 'stars.csv'), newline='') as f:
            for row in csv.DictReader(f):
                hips.append(int(row['hip']))
                ras.append(float(row['ra']))
                decs.append(float(row['dec']))
                mags.append(float(row['mag']))
                cons.append(row['con'])
                if row['proper']:
                    label = row['proper']
                elif row['bayer']:
                    label = f"{row['bayer']} {row['con']}"
                elif row['flam']:
                    label = f"{row['flam']} {row['con']}"
                else:
                    label = f"HIP {row['hip']}"
                labels.append(label)
        dsos = []
        with open(os.path.join(data_dir, 'dso.csv'), newline='') as f:
            for row in csv.DictReader(f):
                dsos.append({
                    'desig': row['desig'],
                    'name': row['name'],
                    'type': DSO_TYPES.get(row['type'], row['type']),
                    'con': row['con'],
                    'mag': float(row['mag']) if row['mag'] else None,
                    'vec': radec_to_vec(float(row['ra']), float(row['dec'])),
                    'ra': float(row['ra']),
                    'dec': float(row['dec']),
                })
        return cls(
            star_hip=np.array(hips),
            star_vec=radec_to_vec(np.array(ras), np.array(decs)),
            star_mag=np.array(mags),
            star_label=labels,
            star_con=cons,
        ), dsos


class PlateSolver:
    def __init__(self, db_path=DB_PATH, data_dir=DATA_DIR):
        self.t3 = tetra3.Tetra3(load_database=db_path)
        self.catalog, self.dsos = Catalog.load(data_dir)
        self.dso_vecs = np.array([d['vec'] for d in self.dsos])

    # ------------------------------------------------------------------ solve

    def solve(self, image: Image.Image, fov_estimate=None, fov_max_error=None,
              solve_timeout=20000):
        """Solve an image; returns a JSON-serializable result dict."""
        img = image.convert('L')
        width, height = img.size

        centroids = tetra3.get_centroids_from_image(img)
        if len(centroids) < 4:
            return {'solved': False,
                    'error': f'Only {len(centroids)} stars detected - need at '
                             'least 4. Try a clearer or longer-exposure image.',
                    'n_detected': int(len(centroids)),
                    'centroids': _centroids_json(centroids)}

        kwargs = dict(return_matches=True, solve_timeout=solve_timeout)
        if fov_estimate:
            kwargs.update(fov_estimate=float(fov_estimate))
            if fov_max_error:
                kwargs['fov_max_error'] = float(fov_max_error)

        result = self.t3.solve_from_centroids(centroids, (height, width), **kwargs)

        if result.get('RA') is None:
            return {'solved': False,
                    'error': 'No match found. The solver database covers fields '
                             'of view of roughly 10-75 degrees; very narrow '
                             '(telescope) or distorted images may not solve. '
                             'If you know the field of view, supply it as a hint.',
                    'n_detected': int(len(centroids)),
                    'centroids': _centroids_json(centroids)}

        return self._build_solution(result, centroids, width, height)

    # ----------------------------------------------------- refine + uncertainty

    def _build_solution(self, result, centroids, width, height):
        fov_deg = float(result['FOV'])
        matched_cent = np.asarray(result['matched_centroids'], dtype=float)  # (N,2) y,x
        matched_stars = np.asarray(result['matched_stars'], dtype=float)     # (N,3) ra,dec,mag
        matched_ids = [int(i) for i in np.atleast_1d(result['matched_catID'])]
        N = len(matched_cent)

        cx, cy = width / 2.0, height / 2.0
        f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)

        # Camera-frame unit vectors for measured centroids
        u = np.stack([(matched_cent[:, 1] - cx),
                      (matched_cent[:, 0] - cy),
                      np.full(N, f)], axis=1)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        # Equatorial unit vectors for the matched catalog stars
        v = radec_to_vec(matched_stars[:, 0], matched_stars[:, 1])

        R = _wahba(u, v)

        # Least-squares refinement of (rotation, focal length) in pixel space,
        # then covariance from the Jacobian and the post-fit residuals.
        R, f, cov4, sigma_px, resid_px = _refine_and_covariance(
            R, f, matched_cent, v, cx, cy)

        fov_deg = 2.0 * math.degrees(math.atan((width / 2.0) / f))
        ra_c, dec_c, roll = _orientation_angles(R)

        # Propagate cov(rotation, ln f) -> cov(RA, Dec, roll, FOV) numerically.
        sig = _propagate_sigmas(R, f, width, cov4)

        rmse_arcsec = _angular_rmse(R, f, matched_cent, v, cx, cy)

        sol = {
            'solved': True,
            'image': {'width': width, 'height': height},
            'orientation': {
                'ra': ra_c, 'dec': dec_c, 'roll': roll,
                'fov': fov_deg,
                'sigma_ra': sig['ra'], 'sigma_dec': sig['dec'],
                'sigma_roll': sig['roll'], 'sigma_fov': sig['fov'],
                'sigma_pointing_arcsec': sig['pointing_arcsec'],
                'ra_hms': _fmt_hms(ra_c), 'dec_dms': _fmt_dms(dec_c),
            },
            'quality': {
                'n_detected': int(len(centroids)),
                'n_matched': int(N),
                'rmse_arcsec': rmse_arcsec,
                'rmse_pixels': sigma_px,
                'false_match_prob': float(result.get('Prob') or 0.0),
                'solve_time_ms': float(result.get('T_solve') or 0.0),
                'residuals_px': [round(float(r), 3) for r in resid_px],
            },
            'centroids': _centroids_json(centroids),
        }
        sol['matched_stars'] = self._matched_star_info(matched_cent, matched_ids,
                                                       matched_stars)
        sol['annotations'] = self._annotate(R, f, width, height)
        return sol

    # ------------------------------------------------------------- annotation

    def _project(self, R, f, vecs, cx, cy):
        """Project equatorial unit vectors -> pixel coords. Returns (px, vis)."""
        w = vecs @ R.T
        vis = w[..., 2] > 1e-9
        with np.errstate(divide='ignore', invalid='ignore'):
            x = cx + f * w[..., 0] / w[..., 2]
            y = cy + f * w[..., 1] / w[..., 2]
        return np.stack([x, y], axis=-1), vis

    def _matched_star_info(self, matched_cent, matched_ids, matched_stars):
        out = []
        cat = self.catalog
        hip_index = {h: i for i, h in enumerate(cat.star_hip)}
        for k, hip in enumerate(matched_ids):
            i = hip_index.get(hip)
            label = cat.star_label[i] if i is not None else f'HIP {hip}'
            con = cat.star_con[i] if i is not None else ''
            out.append({
                'hip': hip,
                'label': label,
                'con': con,
                'mag': round(float(matched_stars[k, 2]), 2),
                'ra': round(float(matched_stars[k, 0]), 5),
                'dec': round(float(matched_stars[k, 1]), 5),
                'x': round(float(matched_cent[k, 1]), 2),
                'y': round(float(matched_cent[k, 0]), 2),
            })
        return out

    def _annotate(self, R, f, width, height):
        cx, cy = width / 2.0, height / 2.0
        cat = self.catalog
        fov_deg = 2.0 * math.degrees(math.atan((width / 2.0) / f))

        # --- catalog stars in the frame
        px, vis = self._project(R, f, cat.star_vec, cx, cy)
        margin = 0.02 * max(width, height)
        in_frame = vis & (px[:, 0] > -margin) & (px[:, 0] < width + margin) \
                       & (px[:, 1] > -margin) & (px[:, 1] < height + margin)
        idx = np.flatnonzero(in_frame)
        idx = idx[np.argsort(cat.star_mag[idx])][:300]
        stars = [{
            'hip': int(cat.star_hip[i]),
            'label': cat.star_label[i],
            'mag': round(float(cat.star_mag[i]), 2),
            'x': round(float(px[i, 0]), 1),
            'y': round(float(px[i, 1]), 1),
            'named': not cat.star_label[i].startswith('HIP '),
        } for i in idx]

        # --- constellation at field center: vote among nearest bright stars
        boresight = R.T @ np.array([0.0, 0.0, 1.0])
        d = cat.star_vec @ boresight
        near = np.argsort(-d)[:9]
        votes = {}
        for i in near:
            c = cat.star_con[i]
            if c:
                votes[c] = votes.get(c, 0) + 1
        con_abbr = max(votes, key=votes.get) if votes else ''
        constellation = CONSTELLATION_NAMES.get(con_abbr, con_abbr)

        # --- DSOs in the frame
        dpx, dvis = self._project(R, f, self.dso_vecs, cx, cy)
        dsos = []
        for j, dso in enumerate(self.dsos):
            if not dvis[j]:
                continue
            x, y = dpx[j]
            if -margin < x < width + margin and -margin < y < height + margin:
                dsos.append({**{k: dso[k] for k in
                                ('desig', 'name', 'type', 'con', 'mag', 'ra', 'dec')},
                             'x': round(float(x), 1), 'y': round(float(y), 1)})
        dsos.sort(key=lambda dd: dd['mag'] if dd['mag'] is not None else 99)
        dsos = dsos[:40]

        # --- RA/Dec grid
        grid = _grid_lines(self._project, R, f, width, height, fov_deg)

        # --- north arrow at center: direction of increasing Dec
        ra_c, dec_c = vec_to_radec(boresight)
        north = _local_direction(self._project, R, f, cx, cy, ra_c, dec_c, ddec=0.1)
        east = _local_direction(self._project, R, f, cx, cy, ra_c, dec_c,
                                dra=0.1 / max(math.cos(math.radians(dec_c)), 1e-6))

        return {
            'stars': stars,
            'dsos': dsos,
            'grid': grid,
            'constellation': constellation,
            'constellation_abbr': con_abbr,
            'north': north,
            'east': east,
        }


# ============================================================ math helpers

def _wahba(u, v):
    """Optimal rotation R (v -> u frame) via SVD (Kabsch/Wahba)."""
    B = u.T @ v
    U, _, Vt = np.linalg.svd(B)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def _rot_small(theta):
    """Rotation matrix for a small rotation vector (exact Rodrigues)."""
    th = np.linalg.norm(theta)
    if th < 1e-15:
        return np.eye(3)
    k = theta / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def _project_pix(R, f, v, cx, cy):
    w = v @ R.T
    return np.stack([cx + f * w[:, 0] / w[:, 2],
                     cy + f * w[:, 1] / w[:, 2]], axis=1)


def _refine_and_covariance(R, f, matched_cent, v, cx, cy, iters=3):
    """Gauss-Newton refinement over (rotation, ln f); returns covariance.

    Parameters p = (dtheta_x, dtheta_y, dtheta_z, dln_f): small rotation in the
    camera frame applied as R <- dR @ R, plus log focal-length scale.
    Covariance of p is sigma_px^2 (J^T J)^-1 with sigma_px^2 estimated from the
    post-fit pixel residuals with 2N - 4 degrees of freedom.
    """
    meas = np.stack([matched_cent[:, 1], matched_cent[:, 0]], axis=1)  # x,y
    N = len(meas)
    eps_rot, eps_f = 1e-6, 1e-6

    for _ in range(iters):
        pred = _project_pix(R, f, v, cx, cy)
        r = (meas - pred).ravel()
        J = np.zeros((2 * N, 4))
        for a in range(3):
            dth = np.zeros(3)
            dth[a] = eps_rot
            p_plus = _project_pix(_rot_small(dth) @ R, f, v, cx, cy)
            J[:, a] = ((p_plus - pred) / eps_rot).ravel()
        p_plus = _project_pix(R, f * math.exp(eps_f), v, cx, cy)
        J[:, 3] = ((p_plus - pred) / eps_f).ravel()
        dp, *_ = np.linalg.lstsq(J, r, rcond=None)
        R = _rot_small(dp[:3]) @ R
        f = f * math.exp(dp[3])

    pred = _project_pix(R, f, v, cx, cy)
    res = meas - pred
    resid_norm = np.linalg.norm(res, axis=1)
    dof = max(2 * N - 4, 1)
    sigma_px = math.sqrt(float(np.sum(res ** 2)) / dof)
    JTJ = J.T @ J
    cov4 = sigma_px ** 2 * np.linalg.inv(JTJ)
    return R, f, cov4, sigma_px, resid_norm


def _orientation_angles(R):
    """(RA, Dec) of boresight and roll = PA of celestial north from image up,
    counter-clockwise positive, in degrees."""
    boresight = R.T @ np.array([0.0, 0.0, 1.0])
    ra_c, dec_c = vec_to_radec(boresight)
    ra_c, dec_c = float(ra_c), float(dec_c)
    # Celestial north tangent direction at the boresight, in camera frame
    ra_r, dec_r = math.radians(ra_c), math.radians(dec_c)
    north_eq = np.array([-math.sin(dec_r) * math.cos(ra_r),
                         -math.sin(dec_r) * math.sin(ra_r),
                         math.cos(dec_r)])
    n_cam = R @ north_eq
    # Image up is -y; angle CCW from up: atan2(-x_component, -y_component)
    roll = math.degrees(math.atan2(-n_cam[0], -n_cam[1])) % 360.0
    return ra_c, dec_c, roll


def _propagate_sigmas(R, f, width, cov4):
    """Map cov(dtheta[3], ln f) to 1-sigma of RA, Dec, roll (deg) and FOV (deg)
    via a numerical Jacobian."""
    def angles(p):
        Rp = _rot_small(p[:3]) @ R
        fp = f * math.exp(p[3])
        ra, dec, roll = _orientation_angles(Rp)
        fov = 2.0 * math.degrees(math.atan((width / 2.0) / fp))
        return np.array([ra, dec, roll, fov])

    a0 = angles(np.zeros(4))
    eps = 1e-7
    J = np.zeros((4, 4))
    for k in range(4):
        p = np.zeros(4)
        p[k] = eps
        da = angles(p) - a0
        # unwrap RA and roll across 0/360
        da[0] = (da[0] + 180) % 360 - 180
        da[2] = (da[2] + 180) % 360 - 180
        J[:, k] = da / eps
    cov_out = J @ cov4 @ J.T
    sig = np.sqrt(np.maximum(np.diag(cov_out), 0.0))
    # Cross-boresight pointing 1-sigma (arcsec, total over the two tilt axes)
    pointing_rad = math.sqrt(max(cov4[0, 0] + cov4[1, 1], 0.0))
    return {
        'ra': float(sig[0]), 'dec': float(sig[1]),
        'roll': float(sig[2]), 'fov': float(sig[3]),
        'pointing_arcsec': float(pointing_rad * ARCSEC),
    }


def _angular_rmse(R, f, matched_cent, v, cx, cy):
    """RMS angular separation (arcsec) between measured directions and
    rotated catalog directions."""
    N = len(matched_cent)
    u = np.stack([(matched_cent[:, 1] - cx),
                  (matched_cent[:, 0] - cy),
                  np.full(N, f)], axis=1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = v @ R.T
    dots = np.clip(np.sum(u * w, axis=1), -1, 1)
    ang = np.arccos(dots)
    return float(np.sqrt(np.mean(ang ** 2)) * ARCSEC)


def _local_direction(project, R, f, cx, cy, ra, dec, dra=0.0, ddec=0.0):
    """Unit pixel-space direction of a small step in RA/Dec at the center."""
    v0 = radec_to_vec(ra, dec)
    v1 = radec_to_vec(ra + dra, dec + ddec)
    p, _ = project(R, f, np.stack([v0, v1]), cx, cy)
    d = p[1] - p[0]
    n = np.linalg.norm(d)
    if n < 1e-12:
        return [0.0, -1.0]
    return [float(d[0] / n), float(d[1] / n)]


def _grid_lines(project, R, f, width, height, fov_deg):
    """RA/Dec grid as pixel-space polylines clipped near the frame."""
    if fov_deg > 45:
        step = 10.0
    elif fov_deg > 20:
        step = 5.0
    elif fov_deg > 8:
        step = 2.0
    else:
        step = 1.0
    cx, cy = width / 2.0, height / 2.0
    boresight = R.T @ np.array([0.0, 0.0, 1.0])
    ra_c, dec_c = vec_to_radec(boresight)
    half = fov_deg * 0.9  # generous half-extent in degrees

    lines = []
    margin = 0.25 * max(width, height)

    def clip_and_emit(pts_px, vis, label, kind):
        seg = []
        for (x, y), ok in zip(pts_px, vis):
            inside = ok and -margin < x < width + margin and -margin < y < height + margin
            if inside:
                seg.append([round(float(x), 1), round(float(y), 1)])
            else:
                if len(seg) >= 2:
                    lines.append({'kind': kind, 'label': label, 'points': seg})
                seg = []
        if len(seg) >= 2:
            lines.append({'kind': kind, 'label': label, 'points': seg})

    dec_lo = max(-90.0, math.floor((dec_c - half) / step) * step)
    dec_hi = min(90.0, math.ceil((dec_c + half) / step) * step)

    # RA span widens at high declination
    cosd = max(math.cos(math.radians(min(abs(dec_c) + half, 89.5))), 0.02)
    ra_half = min(180.0, half / cosd)
    ra_lo = math.floor((ra_c - ra_half) / step) * step
    ra_hi = math.ceil((ra_c + ra_half) / step) * step

    # Lines of constant declination
    decs = np.arange(dec_lo, dec_hi + step / 2, step)
    ras_sample = np.linspace(ra_lo, ra_hi, 120)
    for dec in decs:
        vecs = radec_to_vec(ras_sample, np.full_like(ras_sample, dec))
        px, vis = project(R, f, vecs, cx, cy)
        clip_and_emit(px, vis, _fmt_deg(dec), 'dec')

    # Lines of constant right ascension
    decs_sample = np.linspace(max(-90, dec_lo - step), min(90, dec_hi + step), 120)
    for ra in np.arange(ra_lo, ra_hi + step / 2, step):
        ra_n = ra % 360.0
        vecs = radec_to_vec(np.full_like(decs_sample, ra_n), decs_sample)
        px, vis = project(R, f, vecs, cx, cy)
        clip_and_emit(px, vis, _fmt_ra(ra_n), 'ra')

    return lines


# ============================================================ formatting

def _fmt_hms(ra_deg):
    h = ra_deg / 15.0
    hh = int(h)
    m = (h - hh) * 60
    mm = int(m)
    ss = (m - mm) * 60
    return f'{hh:02d}h {mm:02d}m {ss:04.1f}s'


def _fmt_dms(dec_deg):
    sign = '-' if dec_deg < 0 else '+'
    d = abs(dec_deg)
    dd = int(d)
    m = (d - dd) * 60
    mm = int(m)
    ss = (m - mm) * 60
    return f'{sign}{dd:02d}° {mm:02d}′ {ss:04.1f}″'


def _fmt_deg(dec):
    return f'{dec:+.0f}°'


def _fmt_ra(ra):
    h = ra / 15.0
    if abs(h - round(h)) < 1e-6:
        return f'{int(round(h))}h'
    return f'{h:.1f}h'


def _centroids_json(centroids):
    return [[round(float(c[1]), 2), round(float(c[0]), 2)] for c in centroids]
