/* Epsilon — starfield plate solver frontend */
'use strict';

const $ = id => document.getElementById(id);
const dropzone = $('dropzone'), fileInput = $('file-input');
const viewer = $('viewer'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const solveBtn = $('solve-btn'), statusBox = $('status'), resultPanel = $('result');

let img = null;        // HTMLImageElement of the loaded picture
let imgBlob = null;    // Blob sent to the server
let solution = null;   // last solve response

/* ---------------------------------------------------------- image intake */

function loadBlob(blob) {
  if (!blob || !blob.type.startsWith('image/')) return;
  imgBlob = blob;
  const url = URL.createObjectURL(blob);
  const im = new Image();
  im.onload = () => {
    img = im;
    solution = null;
    resultPanel.hidden = true;
    dropzone.hidden = true;
    viewer.hidden = false;
    solveBtn.disabled = false;
    draw();
    solve(); // auto-solve on load
  };
  im.src = url;
}

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', e => { if (e.key === 'Enter') fileInput.click(); });
fileInput.addEventListener('change', () => loadBlob(fileInput.files[0]));

for (const ev of ['dragover', 'dragenter']) {
  document.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add('drag'); });
}
for (const ev of ['dragleave', 'drop']) {
  document.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove('drag'); });
}
document.addEventListener('drop', e => {
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) loadBlob(f);
});
document.addEventListener('paste', e => {
  for (const item of e.clipboardData.items) {
    if (item.type.startsWith('image/')) { loadBlob(item.getAsFile()); return; }
  }
});

document.querySelectorAll('button.example').forEach(btn => {
  btn.addEventListener('click', async e => {
    e.stopPropagation();
    const r = await fetch(btn.dataset.src);
    loadBlob(await r.blob());
  });
});

$('reset-btn').addEventListener('click', () => {
  img = null; imgBlob = null; solution = null;
  viewer.hidden = true; dropzone.hidden = false;
  resultPanel.hidden = true; solveBtn.disabled = true;
  setStatus(null);
});

/* --------------------------------------------------------------- solving */

function setStatus(text, cls) {
  if (!text) { statusBox.hidden = true; return; }
  statusBox.hidden = false;
  statusBox.textContent = text;
  statusBox.className = cls || '';
}

async function solve() {
  if (!imgBlob) return;
  solveBtn.disabled = true;
  setStatus('Solving… extracting stars and matching patterns', 'busy');
  const form = new FormData();
  form.append('image', imgBlob, 'starfield');
  const fov = $('fov-hint').value, err = $('fov-err').value;
  if (fov) form.append('fov_estimate', fov);
  if (fov && err) form.append('fov_max_error', err);
  try {
    const resp = await fetch('/api/solve', { method: 'POST', body: form });
    const data = await resp.json();
    solution = data;
    if (!data.solved) {
      setStatus(data.error || 'Solve failed.', 'err');
      resultPanel.hidden = true;
    } else {
      setStatus(null);
      showResult(data);
    }
  } catch (e) {
    setStatus('Request failed: ' + e.message, 'err');
  } finally {
    solveBtn.disabled = false;
    draw();
  }
}
solveBtn.addEventListener('click', solve);

/* -------------------------------------------------------------- results */

function fmtSig(value, sigma, unit, digits) {
  return `${value.toFixed(digits)}${unit} <span class="pm">± ${fmtSmall(sigma)}${unit === '°' ? '°' : unit}</span>`;
}
function fmtSmall(x) {
  if (x === 0) return '0';
  if (x >= 0.01) return x.toFixed(3);
  return x.toExponential(1);
}
function fmtAngle(deg) {
  // pick a friendly unit for small angles given in degrees
  const as = deg * 3600;
  if (as < 90) return as.toFixed(1) + '″';
  if (as < 5400) return (as / 60).toFixed(2) + '′';
  return deg.toFixed(3) + '°';
}

function showResult(d) {
  const o = d.orientation, q = d.quality, a = d.annotations;
  $('const-badge').textContent = a.constellation ? '♦ ' + a.constellation : '';
  $('r-ra').innerHTML = `${o.ra_hms}<span class="pm">${o.ra.toFixed(4)}° ± ${fmtAngle(o.sigma_ra)}</span>`;
  $('r-dec').innerHTML = `${o.dec_dms}<span class="pm">${o.dec.toFixed(4)}° ± ${fmtAngle(o.sigma_dec)}</span>`;
  $('r-roll').innerHTML = `${o.roll.toFixed(2)}°<span class="pm">± ${fmtAngle(o.sigma_roll)} (N from image up, CCW)</span>`;
  $('r-fov').innerHTML = `${o.fov.toFixed(2)}°<span class="pm">± ${fmtAngle(o.sigma_fov)} (horizontal)</span>`;

  $('u-point').textContent = fmtAngle(o.sigma_pointing_arcsec / 3600) + ' on sky';
  $('u-radec').textContent = `${fmtAngle(o.sigma_ra)} / ${fmtAngle(o.sigma_dec)}`;
  $('u-roll').textContent = fmtAngle(o.sigma_roll);
  $('u-fov').textContent = fmtAngle(o.sigma_fov);
  $('u-rmse').textContent = `${q.rmse_arcsec.toFixed(1)}″  (${q.rmse_pixels.toFixed(2)} px)`;
  $('u-prob').textContent = q.false_match_prob < 1e-12
    ? '< 10⁻¹²' : q.false_match_prob.toExponential(1);
  $('u-note').textContent =
    `1σ from the least-squares covariance over ${q.n_matched} matched stars ` +
    `(of ${q.n_detected} detected), scaled by post-fit residuals. ` +
    `Solve time ${q.solve_time_ms.toFixed(0)} ms.`;

  const named = a.stars.filter(s => s.named);
  $('star-count').textContent = `${q.n_matched} matched · ${named.length} named in field`;
  $('star-table').innerHTML =
    '<tr><th>star</th><th>mag</th><th>HIP</th></tr>' +
    named.slice(0, 80).map(s =>
      `<tr><td>${esc(s.label)}</td><td class="num">${s.mag.toFixed(1)}</td><td class="num">${s.hip}</td></tr>`
    ).join('');

  $('dso-count').textContent = String(a.dsos.length);
  $('dso-table').innerHTML = a.dsos.length
    ? '<tr><th>object</th><th>type</th><th>mag</th></tr>' +
      a.dsos.map(o2 => {
        const nm = o2.name && o2.name !== o2.desig ? `${o2.desig} — ${o2.name}` : o2.desig;
        return `<tr><td>${esc(nm)}</td><td>${esc(o2.type)}</td><td class="num">${o2.mag == null ? '' : o2.mag.toFixed(1)}</td></tr>`;
      }).join('')
    : '<tr><td class="dim">none above the catalog cutoff</td></tr>';

  resultPanel.hidden = false;
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

/* -------------------------------------------------------------- drawing */

const layers = ['grid', 'matched', 'names', 'dsos', 'detected', 'compass'];
layers.forEach(l => $('ly-' + l).addEventListener('change', draw));
const on = l => $('ly-' + l).checked;

function draw() {
  if (!img) return;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  if (!solution) return;

  // solver worked on a possibly-downscaled image; map back to original pixels
  const k = 1 / (solution.scale || 1);
  const lw = Math.max(1, canvas.width / 900);   // line width that survives scaling
  const fs = Math.max(11, canvas.width / 75);   // font size

  if (on('detected') && solution.centroids) {
    ctx.strokeStyle = 'rgba(140,150,180,0.8)';
    ctx.lineWidth = lw;
    for (const [x, y] of solution.centroids) {
      ctx.beginPath(); ctx.arc(x * k, y * k, 4 * lw, 0, 7); ctx.stroke();
    }
  }
  if (!solution.solved) return;
  const a = solution.annotations;

  if (on('grid')) drawGrid(a.grid, k, lw, fs);
  if (on('matched')) drawMatched(solution.matched_stars, k, lw);
  if (on('names')) drawNames(a.stars, k, lw, fs);
  if (on('dsos')) drawDsos(a.dsos, k, lw, fs);
  if (on('compass')) drawCompass(a, lw, fs);
}

function drawGrid(grid, k, lw, fs) {
  ctx.lineWidth = lw;
  ctx.font = `${fs * 0.85}px system-ui`;
  for (const line of grid) {
    ctx.strokeStyle = line.kind === 'ra' ? 'rgba(110,168,255,0.30)' : 'rgba(255,186,110,0.30)';
    ctx.beginPath();
    line.points.forEach(([x, y], i) => i ? ctx.lineTo(x * k, y * k) : ctx.moveTo(x * k, y * k));
    ctx.stroke();
    // label at the first in-frame point
    const p = line.points[Math.floor(line.points.length / 2)];
    ctx.fillStyle = line.kind === 'ra' ? 'rgba(110,168,255,0.75)' : 'rgba(255,186,110,0.75)';
    ctx.fillText(line.label, p[0] * k + 3, p[1] * k - 3);
  }
}

function drawMatched(stars, k, lw) {
  ctx.strokeStyle = 'rgba(111,227,165,0.95)';
  ctx.lineWidth = lw * 1.2;
  for (const s of stars) {
    ctx.beginPath(); ctx.arc(s.x * k, s.y * k, 7 * lw, 0, 7); ctx.stroke();
  }
}

function drawNames(stars, k, lw, fs) {
  ctx.font = `${fs}px system-ui`;
  for (const s of stars) {
    if (!s.named) continue;
    ctx.fillStyle = 'rgba(223,230,245,0.95)';
    ctx.shadowColor = 'rgba(0,0,0,0.9)'; ctx.shadowBlur = 4 * lw;
    ctx.fillText(s.label, s.x * k + 9 * lw, s.y * k - 6 * lw);
    ctx.shadowBlur = 0;
  }
}

function drawDsos(dsos, k, lw, fs) {
  ctx.font = `${fs * 0.9}px system-ui`;
  for (const d of dsos) {
    const x = d.x * k, y = d.y * k, r = 9 * lw;
    ctx.strokeStyle = 'rgba(255,140,200,0.9)';
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x - r, y); ctx.lineTo(x + r, y);
    ctx.moveTo(x, y - r); ctx.lineTo(x, y + r);
    ctx.stroke();
    ctx.fillStyle = 'rgba(255,140,200,0.9)';
    ctx.shadowColor = 'rgba(0,0,0,0.9)'; ctx.shadowBlur = 4 * lw;
    ctx.fillText(d.desig, x + r + 2, y + 4);
    ctx.shadowBlur = 0;
  }
}

/* ---------------------------------------------------------- export actions */

$('copy-coords-btn').addEventListener('click', () => {
  if (!solution || !solution.solved) return;
  const o = solution.orientation;
  const text =
    `RA:  ${o.ra_hms}  (${o.ra.toFixed(6)}°)\n` +
    `Dec: ${o.dec_dms}  (${o.dec.toFixed(6)}°)\n` +
    `Roll: ${o.roll.toFixed(3)}°\n` +
    `FOV: ${o.fov.toFixed(3)}° (horizontal)`;
  navigator.clipboard.writeText(text).then(() => {
    const btn = $('copy-coords-btn');
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = 'Copy coords'; }, 1800);
  });
});

$('download-img-btn').addEventListener('click', () => {
  if (!canvas) return;
  canvas.toBlob(blob => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'epsilon-solved.png';
    a.click();
    URL.revokeObjectURL(a.href);
  }, 'image/png');
});

$('download-json-btn').addEventListener('click', () => {
  if (!solution) return;
  const blob = new Blob([JSON.stringify(solution, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'epsilon-solve.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

function drawCompass(a, lw, fs) {
  const cx = canvas.width - 60 * lw, cy = 60 * lw, L = 38 * lw;
  ctx.lineWidth = lw * 1.5;
  ctx.font = `bold ${fs}px system-ui`;
  for (const [vec, label, color] of [[a.north, 'N', '#ffba6e'], [a.east, 'E', '#6ea8ff']]) {
    ctx.strokeStyle = color; ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + vec[0] * L, cy + vec[1] * L);
    ctx.stroke();
    ctx.shadowColor = 'rgba(0,0,0,0.9)'; ctx.shadowBlur = 4 * lw;
    ctx.fillText(label, cx + vec[0] * (L + 14 * lw) - fs / 3, cy + vec[1] * (L + 14 * lw) + fs / 3);
    ctx.shadowBlur = 0;
  }
  // center crosshair marking the solved boresight
  const mx = canvas.width / 2, my = canvas.height / 2, r = 14 * lw;
  ctx.strokeStyle = 'rgba(223,230,245,0.7)';
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(mx - r, my); ctx.lineTo(mx - r / 3, my);
  ctx.moveTo(mx + r / 3, my); ctx.lineTo(mx + r, my);
  ctx.moveTo(mx, my - r); ctx.lineTo(mx, my - r / 3);
  ctx.moveTo(mx, my + r / 3); ctx.lineTo(mx, my + r);
  ctx.stroke();
}
