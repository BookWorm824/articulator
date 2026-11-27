// Pieces of clay to add to a sculpture (no page or three.js code in here, so it can be tested on its own).
// Each maker returns a closed skin { pos: Float32Array, idx: Uint32Array } in mm, round its own middle, with its "up"
// along z, made of fairly even triangles (the clay engine adds finer ones where you sculpt).

function icosphere(sub) {
  const t = (1 + Math.sqrt(5)) / 2;
  let v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
           [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  const norm = p => { const l = Math.hypot(...p); return p.map(x => x / l); };
  v = v.map(norm);
  for (let s = 0; s < sub; s++) {
    const mid = new Map(), nf = [];
    const m = (a, b) => {
      const k = a < b ? a * 1e6 + b : b * 1e6 + a;
      if (!mid.has(k)) { v.push(norm(v[a].map((x, i) => (x + v[b][i]) / 2))); mid.set(k, v.length - 1); }
      return mid.get(k);
    };
    for (const [a, b, c] of f) { const ab = m(a, b), bc = m(b, c), ca = m(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    f = nf;
  }
  return { dirs: v, faces: f };
}

function fromDirs(sub, place) {
  // a shape that can be seen whole from its middle: each direction from the middle is pushed out to the skin
  const { dirs, faces } = icosphere(sub);
  const pos = new Float32Array(dirs.length * 3);
  dirs.forEach((d, i) => pos.set(place(d), i * 3));
  return { pos, idx: Uint32Array.from(faces.flat()) };
}

const subFor = size => (size > 60 ? 5 : 4);          // about 5000 or 20000 triangles

export function ball(d) {
  const r = d / 2;
  return fromDirs(subFor(d), ([x, y, z]) => [x * r, y * r, z * r]);
}

export function egg(w, h) {
  // narrower at the top, like an egg standing up
  return fromDirs(subFor(Math.max(w, h)), ([x, y, z]) => {
    const k = 1 - 0.16 * z;
    return [x * w / 2 * k, y * w / 2 * k, z * h / 2];
  });
}

export function block(w, d, h) {
  // a soft-cornered block (a rounded box)
  const p = 8, a = w / 2, b = d / 2, c = h / 2;
  return fromDirs(subFor(Math.max(w, d, h)), ([x, y, z]) => {
    const r = 1 / Math.pow(Math.abs(x / a) ** p + Math.abs(y / b) ** p + Math.abs(z / c) ** p, 1 / p);
    return [x * r, y * r, z * r];
  });
}

export function cylinder(w, h) {
  // a soft-edged cylinder, standing up
  const p = 8, a = w / 2, c = h / 2;
  return fromDirs(subFor(Math.max(w, h)), ([x, y, z]) => {
    const rho = Math.hypot(x, y) / a;
    const r = 1 / Math.pow(rho ** p + Math.abs(z / c) ** p, 1 / p);
    return [x * r, y * r, z * r];
  });
}

export function cone(w, h) {
  // pointed at the top, flat at the bottom (its edges are softened a little)
  const a = w / 2, c = h / 2;
  const out = fromDirs(subFor(Math.max(w, h)), ([x, y, z]) => {
    const rho = Math.hypot(x, y);
    let t = Infinity;
    if (z < -1e-9) t = Math.min(t, -c / z);                           // the flat bottom
    const den = rho + a * z / (2 * c);
    if (den > 1e-9) t = Math.min(t, (a / 2) / den);                   // the sloping side
    return [x * t, y * t, z * t];
  });
  return out;
}

export function ring(w, thick) {
  // a ring (torus) lying flat: w across the outside, thick = how fat the ring is
  const R = (w - thick) / 2, r = thick / 2;
  const nu = Math.max(24, Math.round(w * 1.2)), nv = Math.max(12, Math.round(thick * 2.5));
  const pos = new Float32Array(nu * nv * 3), idx = [];
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const u = 2 * Math.PI * i / nu, v = 2 * Math.PI * j / nv;
    pos.set([(R + r * Math.cos(v)) * Math.cos(u), (R + r * Math.cos(v)) * Math.sin(u), r * Math.sin(v)], (i * nv + j) * 3);
  }
  const at = (i, j) => ((i + nu) % nu) * nv + ((j + nv) % nv);
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
    idx.push(a, b, c, a, c, d);
  }
  return outward({ pos, idx: Uint32Array.from(idx) });
}

function catmull(points, step) {
  // a smooth line through the points, with a point about every `step` mm
  if (points.length < 2) return points.slice();
  const P = [points[0], ...points, points[points.length - 1]], out = [];
  for (let k = 1; k < P.length - 2; k++) {
    const [p0, p1, p2, p3] = [P[k - 1], P[k], P[k + 1], P[k + 2]];
    const len = Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]), n = Math.max(1, Math.ceil(len / step));
    for (let s = 0; s < n; s++) {
      const t = s / n, t2 = t * t, t3 = t2 * t;
      out.push([0, 1, 2].map(i => 0.5 * (2 * p1[i] + (-p0[i] + p2[i]) * t + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t2 + (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t3)));
    }
  }
  out.push(points[points.length - 1]);
  return out;
}

export function tube(points, radius, taper = false) {
  // a round tube along a line (an arm, a leg, a tail), with rounded ends; taper = thinner towards the end
  const path = catmull(points, Math.max(0.3, radius * 0.5));
  if (path.length < 2) return null;
  const seg = Math.max(12, Math.min(32, Math.round(radius * 4))), n = path.length;
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const nrm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const tan = path.map((p, i) => nrm(sub(path[Math.min(n - 1, i + 1)], path[Math.max(0, i - 1)])));
  // frames carried along the line without twisting
  let u = Math.abs(tan[0][2]) < 0.9 ? nrm(cross(tan[0], [0, 0, 1])) : nrm(cross(tan[0], [1, 0, 0]));
  const frames = [];
  for (let i = 0; i < n; i++) {
    if (i) { u = sub(u, tan[i].map(x => x * dot(u, tan[i]))); u = nrm(u); }
    frames.push([u, cross(tan[i], u)]);
  }
  const rad = i => radius * (taper ? 1 - 0.6 * i / (n - 1) : 1);
  const rings = [];                                       // [centre, u, w, r]
  const capRings = 4;
  for (let k = capRings; k >= 1; k--) {                   // the rounded start
    const a = (k / (capRings + 1)) * Math.PI / 2, r = rad(0);
    rings.push([path[0].map((x, j) => x - tan[0][j] * r * Math.sin(a)), frames[0][0], frames[0][1], r * Math.cos(a)]);
  }
  for (let i = 0; i < n; i++) rings.push([path[i], frames[i][0], frames[i][1], rad(i)]);
  for (let k = 1; k <= capRings; k++) {                   // the rounded end
    const a = (k / (capRings + 1)) * Math.PI / 2, r = rad(n - 1);
    rings.push([path[n - 1].map((x, j) => x + tan[n - 1][j] * r * Math.sin(a)), frames[n - 1][0], frames[n - 1][1], r * Math.cos(a)]);
  }
  const pos = [], idx = [];
  for (const [c, a, b, r] of rings) for (let s = 0; s < seg; s++) {
    const t = 2 * Math.PI * s / seg;
    pos.push(...[0, 1, 2].map(j => c[j] + (a[j] * Math.cos(t) + b[j] * Math.sin(t)) * r));
  }
  const R = rings.length;
  const start = pos.length / 3; pos.push(...path[0].map((x, j) => x - tan[0][j] * rad(0)));
  const end = pos.length / 3; pos.push(...path[n - 1].map((x, j) => x + tan[n - 1][j] * rad(n - 1)));
  for (let k = 0; k < R - 1; k++) for (let s = 0; s < seg; s++) {
    const a = k * seg + s, b = k * seg + (s + 1) % seg, c = (k + 1) * seg + (s + 1) % seg, d = (k + 1) * seg + s;
    idx.push(a, b, c, a, c, d);
  }
  for (let s = 0; s < seg; s++) {
    idx.push(start, (s + 1) % seg, s);
    idx.push(end, (R - 1) * seg + s, (R - 1) * seg + (s + 1) % seg);
  }
  return outward({ pos: Float32Array.from(pos), idx: Uint32Array.from(idx) });
}

export function volume({ pos, idx }) {
  let v = 0;
  for (let f = 0; f < idx.length; f += 3) {
    const a = idx[f] * 3, b = idx[f + 1] * 3, c = idx[f + 2] * 3;
    v += (pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1]) - pos[a + 1] * (pos[b] * pos[c + 2] - pos[b + 2] * pos[c]) +
          pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c])) / 6;
  }
  return v;
}

export function outward(m) {
  // triangles facing out (a skin built the other way round is turned over)
  if (volume(m) < 0) for (let f = 0; f < m.idx.length; f += 3) { const t = m.idx[f + 1]; m.idx[f + 1] = m.idx[f + 2]; m.idx[f + 2] = t; }
  return m;
}

export function mirrored(m, axis = 0) {
  // a mirror image (left-right for axis 0): the points mirrored and the triangles turned back the right way
  const pos = m.pos.slice(), idx = m.idx.slice();
  for (let i = axis; i < pos.length; i += 3) pos[i] = -pos[i];
  for (let f = 0; f < idx.length; f += 3) { const t = idx[f + 1]; idx[f + 1] = idx[f + 2]; idx[f + 2] = t; }
  return { pos, idx };
}

export function placed(m, matrix) {
  // the skin moved into place by a 4x4 matrix (column by column, like three.js); a mirroring matrix turns triangles back
  const e = matrix, pos = new Float32Array(m.pos.length);
  for (let i = 0; i < m.pos.length; i += 3) {
    const x = m.pos[i], y = m.pos[i + 1], z = m.pos[i + 2];
    pos[i] = e[0] * x + e[4] * y + e[8] * z + e[12];
    pos[i + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
    pos[i + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
  }
  const det = e[0] * (e[5] * e[10] - e[9] * e[6]) - e[4] * (e[1] * e[10] - e[9] * e[2]) + e[8] * (e[1] * e[6] - e[5] * e[2]);
  const idx = m.idx.slice();
  if (det < 0) for (let f = 0; f < idx.length; f += 3) { const t = idx[f + 1]; idx[f + 1] = idx[f + 2]; idx[f + 2] = t; }
  return { pos, idx };
}

export const MAKERS = {
  ball: s => ball(s[0]), egg: s => egg(s[0], s[2]), block: s => block(s[0], s[1], s[2]),
  cylinder: s => cylinder(s[0], s[2]), cone: s => cone(s[0], s[2]), ring: s => ring(s[0], s[2]),
};
