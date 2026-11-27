// The clay engine for sculpting by hand (no page or three.js code in here, so it can be tested on its own).
//
// A ClayMesh is the model's skin: points (pos), triangles (idx) and which triangles meet at each point (vf).
// - Automatic detail: under the brush, edges longer than the detail size are split in two (a curved middle point, so
//   round shapes stay round), and for the smoothing brushes, edges much shorter than it are folded away. The skin stays
//   closed: every edge always has exactly two triangles.
// - Brushes move the points (build up, carve, puff up, groove, pinch, layer, flatten, fill, shave, smooth, polish, relax,
//   drag, nudge, stamps). Grab and elastic grab are done by the page from where the points started (grabSet/elastic).
// - A mask (0 = free, 1 = protected) on every point: brushes leave protected clay alone. It can be painted, drawn as a
//   box or lasso by the page, inverted, softened, grown or shrunk, and a protected area can become a separate piece.
// - Every stroke is recorded (old and new values of whatever it touched), so undo and redo work even when the stroke
//   added or removed triangles.

const MAX_FACES = 2000000;         // the most triangles a model may have (the recipe's limit too)
const SMALLEST_EDGE = 0.12;        // mm: never finer than this (a printer can't show finer anyway)

export const FALLOFF = {
  soft: t => { const a = 1 - t * t; return a * a; },
  medium: t => 1 - t * t * (3 - 2 * t),
  firm: t => (t < 0.6 ? 1 : (() => { const u = (t - 0.6) / 0.4; return 1 - u * u * (3 - 2 * u); })()),
};

// brushes that wipe detail away may also fold away triangles that are much smaller than needed
// (and the brushes that push clay along, which squash triangles together in front of the brush)
const COARSENS = new Set(['smooth', 'flatten', 'fill', 'shave', 'polish', 'relax', 'drag', 'nudge']);
// brushes that move points from where the stroke started (the page drives them): no new triangles mid-drag
const GRABS = new Set(['pull', 'elastic']);

const smooth01 = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };

// Stamp patterns: a height from -1 (pressed in) to 1 (raised) at (a, b), a = along the stroke, b = across, both -1..1.
export const STAMPS = {
  dot: (a, b) => { const d = Math.hypot(a, b) / 0.8; return d < 1 ? Math.sqrt(1 - d * d) : 0; },
  button: (a, b) => {
    const d = Math.hypot(a, b);
    let h = 0.55 * smooth01(0.92, 0.78, d) + 0.45 * smooth01(0.6, 0.72, d) * smooth01(0.92, 0.8, d);
    for (const [x, y] of [[0.22, 0.22], [-0.22, 0.22], [0.22, -0.22], [-0.22, -0.22]]) h -= 0.9 * smooth01(0.14, 0.06, Math.hypot(a - x, b - y));
    return h;
  },
  scale: (a, b) => {
    // one rounded scale; laid in a row they overlap like a fish or a dragon
    const d = Math.hypot(a + 0.2, b);
    return smooth01(0.95, 0.78, d) * (0.25 + 0.75 * smooth01(-1.1, 0.75, a));
  },
  stitch: (a, b) => {
    // a short dash across the stroke, pressed in (laid in a row: stitches)
    const y = Math.max(0, Math.abs(b) - 0.55), d = Math.hypot(a, y);
    return -smooth01(0.18, 0.07, d);
  },
  fur: (a, b) => {
    let h = 0;
    for (const k of [-0.6, -0.2, 0.2, 0.6]) {
      const off = Math.abs(b - k - 0.18 * a * a), taper = 1 - Math.abs(a);
      if (taper > 0) h = Math.min(h, -smooth01(0.07, 0.025, off) * taper);
    }
    return h;
  },
  star: (a, b) => {
    const ang = Math.atan2(b, a), d = Math.hypot(a, b);
    const k = Math.cos(5 * (ang - Math.PI / 2)) * 0.5 + 0.5, edge = 0.42 + 0.42 * Math.pow(k, 2.2);
    return smooth01(edge, edge - 0.14, d);
  },
  heart: (a, b) => {
    // a heart outline by its distance from the edge; upright on the screen when clicked (b is up)
    const x = Math.abs(a * 0.62), y = b * 0.62 + 0.52;
    let d;
    if (x + y > 1) d = Math.hypot(x - 0.25, y - 0.75) - Math.SQRT2 / 4;
    else {
      const m = 0.5 * Math.max(x + y, 0);
      d = Math.sqrt(Math.min((x * x + (y - 1) * (y - 1)), (x - m) * (x - m) + (y - m) * (y - m))) * Math.sign(x - y);
    }
    return smooth01(0.03, -0.06, d);
  },
  knit: (a, b) => {
    const d = Math.abs(a - 0.6 * Math.abs(b) + 0.2);
    return Math.abs(b) < 0.8 ? smooth01(0.2, 0.08, d) * smooth01(0.8, 0.65, Math.abs(b)) : 0;
  },
};

export class ClayMesh {
  constructor(pos, idx, nrm = null, nV = null, nF = null) {
    this.pos = pos; this.idx = idx;
    this.nV = nV ?? pos.length / 3; this.nF = nF ?? idx.length / 3;
    this.nrm = nrm && nrm.length >= pos.length ? nrm : new Float32Array(pos.length);
    this.tag = new Uint32Array(pos.length / 3); this.gen = 1;
    this.mask = new Float32Array(pos.length / 3);   // 0 = free to sculpt, 1 = protected
    this.maskChanged = false;
    this.onGrow = null;            // called after the arrays were swapped for bigger ones
    this.rec = null;
    this.full = false;             // true once the model holds as many triangles as it may
    this.changedTopology = false;  // true once any triangle was added or removed (saving must then keep the new skin)
    this.buildAdjacency();
    this.allNormals();
  }

  // ------------------------------------------------------------------ bookkeeping
  buildAdjacency() {
    const vf = new Array(this.nV), idx = this.idx;
    for (let i = 0; i < this.nV; i++) vf[i] = [];
    for (let f = 0; f < this.nF; f++) { vf[idx[f * 3]].push(f); vf[idx[f * 3 + 1]].push(f); vf[idx[f * 3 + 2]].push(f); }
    this.vf = vf;
  }

  ensureCapacity(nV, nF) {
    let grew = false;
    if (nV * 3 > this.pos.length) {
      const cap = Math.max(nV, Math.floor(this.pos.length / 3 * 1.5) + 4096);
      const p = new Float32Array(cap * 3); p.set(this.pos.subarray(0, this.nV * 3)); this.pos = p;
      const n = new Float32Array(cap * 3); n.set(this.nrm.subarray(0, this.nV * 3)); this.nrm = n;
      const t = new Uint32Array(cap); t.set(this.tag.subarray(0, this.nV)); this.tag = t;
      const k = new Float32Array(cap); k.set(this.mask.subarray(0, this.nV)); this.mask = k;
      grew = true;
    }
    if (nF * 3 > this.idx.length) {
      const cap = Math.max(nF, Math.floor(this.idx.length / 3 * 1.5) + 8192);
      const q = new Uint32Array(cap * 3); q.set(this.idx.subarray(0, this.nF * 3)); this.idx = q;
      grew = true;
    }
    if (grew && this.onGrow) this.onGrow(this);
  }

  begin() { this.rec = { nV0: this.nV, nF0: this.nF, vOld: new Map(), fOld: new Map(), mOld: new Map(), born: new Map() }; }

  setMask(i, v) {
    const r = this.rec;
    if (r && i < r.nV0 && !r.mOld.has(i)) r.mOld.set(i, this.mask[i]);
    this.mask[i] = v; this.maskChanged = true;
  }

  touchV(i) {
    const r = this.rec;
    if (r && i < r.nV0 && !r.vOld.has(i)) r.vOld.set(i, [this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]]);
  }

  touchF(f) {
    const r = this.rec;
    if (r && f < r.nF0 && !r.fOld.has(f)) r.fOld.set(f, [this.idx[f * 3], this.idx[f * 3 + 1], this.idx[f * 3 + 2]]);
  }

  origin(i) {
    // where a point was when this stroke began (for the layer brush)
    const r = this.rec;
    if (r) {
      const o = r.vOld.get(i) || r.born.get(i);
      if (o) return o;
    }
    return [this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]];
  }

  end() {
    // finish the stroke: what it changed, for undo and redo (null if nothing changed)
    const r = this.rec; this.rec = null;
    if (!r) return null;
    const vIds = Int32Array.from(r.vOld.keys()), fIds = Int32Array.from(r.fOld.keys()), mIds = Int32Array.from(r.mOld.keys());
    if (!vIds.length && !fIds.length && !mIds.length && this.nV === r.nV0 && this.nF === r.nF0) return null;
    const mBefore = Float32Array.from(mIds, i => r.mOld.get(i)), mAfter = Float32Array.from(mIds, i => this.mask[i]);
    const vBefore = new Float32Array(vIds.length * 3), vAfter = new Float32Array(vIds.length * 3);
    vIds.forEach((i, k) => { vBefore.set(r.vOld.get(i), k * 3); vAfter.set(this.pos.subarray(i * 3, i * 3 + 3), k * 3); });
    const fBefore = new Uint32Array(fIds.length * 3), fAfter = new Uint32Array(fIds.length * 3);
    fIds.forEach((f, k) => { fBefore.set(r.fOld.get(f), k * 3); fAfter.set(this.idx.subarray(f * 3, f * 3 + 3), k * 3); });
    return {
      nV0: r.nV0, nF0: r.nF0, nV1: this.nV, nF1: this.nF, vIds, vBefore, vAfter, fIds, fBefore, fAfter, mIds, mBefore, mAfter,
      vNew: this.nV > r.nV0 ? this.pos.slice(r.nV0 * 3, this.nV * 3) : null,
      mNew: this.nV > r.nV0 ? this.mask.slice(r.nV0, this.nV) : null,
      fNew: this.nF > r.nF0 ? this.idx.slice(r.nF0 * 3, this.nF * 3) : null,
      topology: this.nV !== r.nV0 || this.nF !== r.nF0 || fIds.length > 0,
    };
  }

  undo(s) {
    const { vIds, vBefore, fIds, fBefore } = s;
    for (let k = 0; k < vIds.length; k++) this.pos.set(vBefore.subarray(k * 3, k * 3 + 3), vIds[k] * 3);
    if (s.mIds) for (let k = 0; k < s.mIds.length; k++) this.mask[s.mIds[k]] = s.mBefore[k];
    this.maskChanged = true;
    if (s.topology) {
      for (let k = 0; k < fIds.length; k++) this.idx.set(fBefore.subarray(k * 3, k * 3 + 3), fIds[k] * 3);
      this.nV = s.nV0; this.nF = s.nF0;
      this.buildAdjacency();
    }
    this.allNormals();
  }

  redo(s) {
    const { vIds, vAfter, fIds, fAfter } = s;
    if (s.topology) this.ensureCapacity(s.nV1, s.nF1);
    for (let k = 0; k < vIds.length; k++) this.pos.set(vAfter.subarray(k * 3, k * 3 + 3), vIds[k] * 3);
    if (s.mIds) for (let k = 0; k < s.mIds.length; k++) this.mask[s.mIds[k]] = s.mAfter[k];
    if (s.mNew) this.mask.set(s.mNew, s.nV0);
    this.maskChanged = true;
    if (s.topology) {
      for (let k = 0; k < fIds.length; k++) if (fIds[k] < s.nF1) this.idx.set(fAfter.subarray(k * 3, k * 3 + 3), fIds[k] * 3);
      if (s.vNew) this.pos.set(s.vNew, s.nV0 * 3);
      if (s.fNew) this.idx.set(s.fNew, s.nF0 * 3);
      this.nV = s.nV1; this.nF = s.nF1;
      this.buildAdjacency();
    }
    this.allNormals();
  }

  // ------------------------------------------------------------------ normals
  faceCross(f, out) {
    const p = this.pos, i = this.idx, a = i[f * 3] * 3, b = i[f * 3 + 1] * 3, c = i[f * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    out[0] = uy * vz - uz * vy; out[1] = uz * vx - ux * vz; out[2] = ux * vy - uy * vx;
    return out;
  }

  allNormals() {
    const n = this.nrm, idx = this.idx, c = [0, 0, 0];
    n.fill(0, 0, this.nV * 3);
    for (let f = 0; f < this.nF; f++) {
      this.faceCross(f, c);
      for (let k = 0; k < 3; k++) { const v = idx[f * 3 + k] * 3; n[v] += c[0]; n[v + 1] += c[1]; n[v + 2] += c[2]; }
    }
    for (let v = 0; v < this.nV; v++) {
      const l = Math.hypot(n[v * 3], n[v * 3 + 1], n[v * 3 + 2]) || 1;
      n[v * 3] /= l; n[v * 3 + 1] /= l; n[v * 3 + 2] /= l;
    }
  }

  vertexNormal(v) {
    const n = this.nrm, c = [0, 0, 0];
    let x = 0, y = 0, z = 0;
    for (const f of this.vf[v]) { this.faceCross(f, c); x += c[0]; y += c[1]; z += c[2]; }
    const l = Math.hypot(x, y, z) || 1;
    n[v * 3] = x / l; n[v * 3 + 1] = y / l; n[v * 3 + 2] = z / l;
  }

  normalsAround(ids) {
    // fresh normals for these points and the points round them (moving a point tilts its neighbours too)
    const g = ++this.gen, tag = this.tag, idx = this.idx, todo = [];
    for (const i of ids) for (const f of this.vf[i]) for (let k = 0; k < 3; k++) {
      const v = idx[f * 3 + k];
      if (tag[v] !== g) { tag[v] = g; todo.push(v); }
    }
    for (const v of todo) this.vertexNormal(v);
  }

  // ------------------------------------------------------------------ finding points
  neighbours(v) {
    const out = [], idx = this.idx;
    for (const f of this.vf[v]) for (let k = 0; k < 3; k++) {
      const u = idx[f * 3 + k];
      if (u !== v && !out.includes(u)) out.push(u);
    }
    return out;
  }

  d2(i, p) {
    const q = this.pos, dx = q[i * 3] - p.x, dy = q[i * 3 + 1] - p.y, dz = q[i * 3 + 2] - p.z;
    return dx * dx + dy * dy + dz * dz;
  }

  nearest(p, hint = -1) {
    // the closest point of the skin to p: walk from the hint if there is one, else look at every point
    if (hint >= 0 && hint < this.nV && this.vf[hint].length) {
      let cur = hint, best = this.d2(hint, p);
      for (let step = 0; step < 400; step++) {
        let moved = false;
        for (const u of this.neighbours(cur)) { const d = this.d2(u, p); if (d < best) { best = d; cur = u; moved = true; } }
        if (!moved) break;
      }
      return { id: cur, d2: best };
    }
    let id = -1, best = Infinity;
    for (let i = 0; i < this.nV; i++) {
      if (!this.vf[i].length) continue;
      const d = this.d2(i, p);
      if (d < best) { best = d; id = i; }
    }
    return { id, d2: best };
  }

  seedFor(p, r, hint) {
    let s = this.nearest(p, hint);
    if (hint >= 0 && s.d2 > r * r * 0.25) s = this.nearest(p, -1);     // the walk got stuck: look everywhere
    return s.id;
  }

  gather(p, r, o = {}) {
    // the points within r of p: [ids, t] with t = distance / r. Only the part touched (connected) if o.seed is given,
    // and only points facing o.facing (not the far side of a thin part) if given.
    const ids = [], ts = [], r2 = r * r, pos = this.pos, nrm = this.nrm, facing = o.facing;
    const ok = i => !facing || nrm[i * 3] * facing.x + nrm[i * 3 + 1] * facing.y + nrm[i * 3 + 2] * facing.z >= -0.1;
    if (o.seed == null || o.seed < 0) {
      for (let i = 0; i < this.nV; i++) {
        const dx = pos[i * 3] - p.x; if (dx > r || dx < -r) continue;
        const dy = pos[i * 3 + 1] - p.y; if (dy > r || dy < -r) continue;
        const dz = pos[i * 3 + 2] - p.z; if (dz > r || dz < -r) continue;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= r2 || !this.vf[i].length || !ok(i)) continue;
        ids.push(i); ts.push(Math.sqrt(d2) / r);
      }
      return [ids, ts];
    }
    const g = ++this.gen, tag = this.tag, stack = [o.seed];
    tag[o.seed] = g;
    let first = true;
    while (stack.length) {
      const v = stack.pop(), d2 = this.d2(v, p);
      if (d2 >= r2 && !first) continue;
      first = false;
      if (d2 < r2 && ok(v)) { ids.push(v); ts.push(Math.sqrt(d2) / r); }
      for (const u of this.neighbours(v)) if (tag[u] !== g) { tag[u] = g; stack.push(u); }
    }
    return [ids, ts];
  }

  regionFaces(p, r, seed) {
    // the triangles with a corner within r of p (connected to the seed)
    const [ids] = this.gather(p, r, { seed });
    const g = ++this.gen, tag = this.tag, faces = [];
    const ftag = this._ftag && this._ftag.length >= this.nF ? this._ftag : (this._ftag = new Uint32Array(this.idx.length / 3));
    for (const v of ids) for (const f of this.vf[v]) if (ftag[f] !== g) { ftag[f] = g; faces.push(f); }
    void tag;
    return faces;
  }

  // ------------------------------------------------------------------ automatic detail
  edgeFaces(a, b) {
    const out = [], idx = this.idx;
    for (const f of this.vf[a]) if (idx[f * 3] === b || idx[f * 3 + 1] === b || idx[f * 3 + 2] === b) out.push(f);
    return out;
  }

  len2(a, b) {
    const p = this.pos, dx = p[a * 3] - p[b * 3], dy = p[a * 3 + 1] - p[b * 3 + 1], dz = p[a * 3 + 2] - p[b * 3 + 2];
    return dx * dx + dy * dy + dz * dz;
  }

  regionEdges(p, r, seed, test) {
    const faces = this.regionFaces(p, r, seed), seen = new Set(), edges = [], idx = this.idx;
    for (const f of faces) for (let k = 0; k < 3; k++) {
      let a = idx[f * 3 + k], b = idx[f * 3 + (k + 1) % 3];
      if (a > b) { const t = a; a = b; b = t; }
      const key = a * 4194304 + b;
      if (seen.has(key)) continue;
      seen.add(key);
      const l = this.len2(a, b);
      if (test(l)) edges.push([a, b, l]);
    }
    return edges;
  }

  setFace(f, a, b, c) { this.touchF(f); this.idx[f * 3] = a; this.idx[f * 3 + 1] = b; this.idx[f * 3 + 2] = c; }

  addVertex(x, y, z, nx, ny, nz, born = null) {
    this.ensureCapacity(this.nV + 1, this.nF);
    const v = this.nV++;
    this.pos[v * 3] = x; this.pos[v * 3 + 1] = y; this.pos[v * 3 + 2] = z;
    this.nrm[v * 3] = nx; this.nrm[v * 3 + 1] = ny; this.nrm[v * 3 + 2] = nz;
    this.tag[v] = 0;
    this.vf[v] = [];
    if (this.rec) this.rec.born.set(v, born || [x, y, z]);
    return v;
  }

  addFace(a, b, c) {
    this.ensureCapacity(this.nV, this.nF + 1);
    const f = this.nF++;
    this.setFace(f, a, b, c);
    this.vf[a].push(f); this.vf[b].push(f); this.vf[c].push(f);
    return f;
  }

  removeFace(f) {
    const idx = this.idx, last = this.nF - 1;
    for (let k = 0; k < 3; k++) { const l = this.vf[idx[f * 3 + k]], j = l.indexOf(f); if (j >= 0) l.splice(j, 1); }
    if (f !== last) {
      this.touchF(last);
      this.setFace(f, idx[last * 3], idx[last * 3 + 1], idx[last * 3 + 2]);
      for (let k = 0; k < 3; k++) { const l = this.vf[idx[f * 3 + k]], j = l.indexOf(last); if (j >= 0) l[j] = f; }
    } else {
      this.touchF(f);
    }
    this.nF--;
  }

  split(a, b) {
    // put a new point in the middle of edge a-b (bulged out to follow the curve of the surface) and cut both triangles
    const fs = this.edgeFaces(a, b);
    if (fs.length !== 2) return -1;
    const p = this.pos, n = this.nrm;
    const dx = p[b * 3] - p[a * 3], dy = p[b * 3 + 1] - p[a * 3 + 1], dz = p[b * 3 + 2] - p[a * 3 + 2];
    let nx = n[a * 3] + n[b * 3], ny = n[a * 3 + 1] + n[b * 3 + 1], nz = n[a * 3 + 2] + n[b * 3 + 2];
    const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    const L = Math.hypot(dx, dy, dz);
    let bulge = -(dx * (n[a * 3] - n[b * 3]) + dy * (n[a * 3 + 1] - n[b * 3 + 1]) + dz * (n[a * 3 + 2] - n[b * 3 + 2])) / 8;
    bulge = Math.max(-0.2 * L, Math.min(0.2 * L, bulge));
    // where the new point would have been when the stroke began: halfway between where its ends were (layer brush)
    const oa = this.origin(a), ob = this.origin(b);
    const born = [(oa[0] + ob[0]) / 2 + nx * bulge, (oa[1] + ob[1]) / 2 + ny * bulge, (oa[2] + ob[2]) / 2 + nz * bulge];
    const m = this.addVertex((p[a * 3] + p[b * 3]) / 2 + nx * bulge, (p[a * 3 + 1] + p[b * 3 + 1]) / 2 + ny * bulge,
                             (p[a * 3 + 2] + p[b * 3 + 2]) / 2 + nz * bulge, nx, ny, nz, born);
    this.mask[m] = (this.mask[a] + this.mask[b]) / 2;
    for (const f of fs) {
      const idx = this.idx;                                     // (adding a triangle can swap in a bigger list)
      const t = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]];
      let k = 0;
      while (!((t[k] === a && t[(k + 1) % 3] === b) || (t[k] === b && t[(k + 1) % 3] === a))) k++;
      const u = t[k], v = t[(k + 1) % 3], c = t[(k + 2) % 3];
      this.setFace(f, u, m, c);                                 // (u, v, c) becomes (u, m, c) and (m, v, c)
      const lv = this.vf[v]; lv.splice(lv.indexOf(f), 1);
      this.vf[m].push(f);
      this.addFace(m, v, c);
    }
    return m;
  }

  refine(p, r, maxLen, seed) {
    // split every edge near p that is longer than maxLen, longest first, until none are left (or the model is full)
    maxLen = Math.max(SMALLEST_EDGE, maxLen);
    const max2 = maxLen * maxLen;
    let made = 0;
    for (let round = 0; round < 8; round++) {
      if (seed < 0 || !this.vf[seed] || !this.vf[seed].length) seed = this.seedFor(p, r, -1);
      const edges = this.regionEdges(p, r * 1.15, seed, l => l > max2);
      if (!edges.length) break;
      edges.sort((x, y) => y[2] - x[2]);
      for (const [a, b] of edges) {
        if (this.nF + 2 > MAX_FACES) { this.full = true; return made; }
        if (this.len2(a, b) <= max2) continue;
        if (this.split(a, b) >= 0) { made++; this.changedTopology = true; }
      }
    }
    return made;
  }

  collapse(a, b) {
    // fold edge a-b into one point in the middle, if that keeps the skin closed and no triangle turns over
    const fs = this.edgeFaces(a, b);
    if (fs.length !== 2) return false;
    const idx = this.idx, opp = [];
    for (const f of fs) for (let k = 0; k < 3; k++) { const v = idx[f * 3 + k]; if (v !== a && v !== b) opp.push(v); }
    if (opp.length !== 2 || opp[0] === opp[1]) return false;
    if (this.vf[opp[0]].length <= 3 || this.vf[opp[1]].length <= 3) return false;
    if (this.vf[a].length + this.vf[b].length - 4 < 3) return false;
    const na = this.neighbours(a), nb = this.neighbours(b);
    let common = 0;
    for (const u of na) if (nb.includes(u)) { if (u !== opp[0] && u !== opp[1]) return false; common++; }
    if (common !== 2) return false;
    const p = this.pos;
    const q = [(p[a * 3] + p[b * 3]) / 2, (p[a * 3 + 1] + p[b * 3 + 1]) / 2, (p[a * 3 + 2] + p[b * 3 + 2]) / 2];
    // no triangle may turn over (or nearly)
    const c0 = [0, 0, 0];
    for (const v of [a, b]) for (const f of this.vf[v]) {
      if (f === fs[0] || f === fs[1]) continue;
      this.faceCross(f, c0);
      const t = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]].map(i => (i === a || i === b) ? q : [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]);
      const ux = t[1][0] - t[0][0], uy = t[1][1] - t[0][1], uz = t[1][2] - t[0][2];
      const vx = t[2][0] - t[0][0], vy = t[2][1] - t[0][1], vz = t[2][2] - t[0][2];
      const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
      const l0 = Math.hypot(...c0), l1 = Math.hypot(cx, cy, cz);
      if (l1 < 1e-12 || (c0[0] * cx + c0[1] * cy + c0[2] * cz) < 0.3 * l0 * l1) return false;
    }
    this.touchV(a);
    p[a * 3] = q[0]; p[a * 3 + 1] = q[1]; p[a * 3 + 2] = q[2];
    this.removeFace(Math.max(fs[0], fs[1]));
    this.removeFace(Math.min(fs[0], fs[1]));
    for (const f of this.vf[b]) {
      for (let k = 0; k < 3; k++) if (idx[f * 3 + k] === b) {
        const t = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]]; t[k] = a;
        this.setFace(f, t[0], t[1], t[2]);
      }
      this.vf[a].push(f);
    }
    this.vf[b] = [];
    this.changedTopology = true;
    return true;
  }

  coarsen(p, r, minLen, seed) {
    const min2 = minLen * minLen;
    let done = 0;
    if (seed < 0 || !this.vf[seed] || !this.vf[seed].length) seed = this.seedFor(p, r, -1);
    const edges = this.regionEdges(p, r, seed, l => l < min2);
    edges.sort((x, y) => x[2] - y[2]);
    for (const [a, b] of edges) {
      if (!this.vf[a].length || !this.vf[b].length || this.len2(a, b) >= min2) continue;
      if (this.collapse(a, b)) done++;
    }
    if (done) this.normalsAround(this.gather(p, r, { seed: this.seedFor(p, r, -1) })[0]);
    return done;
  }

  // ------------------------------------------------------------------ brushes
  frame(ids, ws) {
    // the brush's own direction (the average facing of the skin under it) and its middle
    const pos = this.pos, nrm = this.nrm;
    let nx = 0, ny = 0, nz = 0, cx = 0, cy = 0, cz = 0, wsum = 0;
    for (let k = 0; k < ids.length; k++) {
      const i = ids[k], w = ws[k] + 1e-6;
      nx += nrm[i * 3] * w; ny += nrm[i * 3 + 1] * w; nz += nrm[i * 3 + 2] * w;
      cx += pos[i * 3] * w; cy += pos[i * 3 + 1] * w; cz += pos[i * 3 + 2] * w; wsum += w;
    }
    const nl = Math.hypot(nx, ny, nz) || 1;
    return { n: [nx / nl, ny / nl, nz / nl], c: [cx / wsum, cy / wsum, cz / wsum] };
  }

  dab(tool, p, o) {
    // one touch of the brush at p. o: r (mm), s (strength 0-1), fall (FALLOFF name), facing ({x,y,z} or null),
    // connected (only the part touched), detail (largest edge in mm, 0 = no automatic detail), seed (a point near p),
    // invert, delta (how far the brush moved since the last touch, for drag and nudge), stamp, dir (stroke direction).
    const r = o.r, s = o.s;
    let seed = this.seedFor(p, r, o.seed ?? -1);
    if (seed < 0) return -1;
    if (o.detail > 0 && !GRABS.has(tool)) {
      let want = o.detail;
      if (tool === 'stamp') want = Math.max(0.15, Math.min(want, r / 15));   // stamps need fine triangles to keep their edges clean
      this.refine(p, r, want, seed);
      if (COARSENS.has(tool)) this.coarsen(p, r, want * 0.4, seed);
      seed = this.seedFor(p, r, seed);
    }
    const [ids, ts] = this.gather(p, r, { facing: o.facing, seed: o.connected ? seed : -1 });
    if (!ids.length) return seed;
    const fall = FALLOFF[o.fall] || FALLOFF.soft, mk = this.mask;
    if (tool === 'mask') {                                  // paint protection (Alt takes it off)
      ids.forEach((i, k) => {
        const w = Math.min(1, fall(ts[k]) * (0.4 + 1.6 * o.s)), m = mk[i];
        this.setMask(i, o.invert ? m * (1 - w) : m + (1 - m) * w);
      });
      return seed;
    }
    const ws = ids.map((i, k) => fall(ts[k]) * (1 - mk[i]));
    for (const i of ids) this.touchV(i);
    const pos = this.pos, nrm = this.nrm, { n, c } = this.frame(ids, ws), sign = o.invert ? -1 : 1;
    const move = (i, x, y, z) => { pos[i * 3] += x; pos[i * 3 + 1] += y; pos[i * 3 + 2] += z; };
    const planeD = i => (pos[i * 3] - c[0]) * n[0] + (pos[i * 3 + 1] - c[1]) * n[1] + (pos[i * 3 + 2] - c[2]) * n[2];

    if (tool === 'raise') {                                 // push the skin out along the brush (a soft dome)
      const amt = sign * r * 0.05 * s;
      ids.forEach((i, k) => move(i, n[0] * amt * ws[k], n[1] * amt * ws[k], n[2] * amt * ws[k]));
    } else if (tool === 'build' || tool === 'carve') {      // clay: fill up to a flat level just above (or below) the skin
      const up = (tool === 'build' ? 1 : -1) * sign, off = r * 0.09 * s;
      const qx = c[0] + n[0] * off * up, qy = c[1] + n[1] * off * up, qz = c[2] + n[2] * off * up;
      ids.forEach((i, k) => {
        const d = (pos[i * 3] - qx) * n[0] + (pos[i * 3 + 1] - qy) * n[1] + (pos[i * 3 + 2] - qz) * n[2];
        if (d * up < 0) { const t = -d * ws[k] * 0.5; move(i, n[0] * t, n[1] * t, n[2] * t); }
      });
    } else if (tool === 'inflate') {                        // every point out along its own facing: things swell
      const amt = sign * r * 0.04 * s;
      ids.forEach((i, k) => move(i, nrm[i * 3] * amt * ws[k], nrm[i * 3 + 1] * amt * ws[k], nrm[i * 3 + 2] * amt * ws[k]));
    } else if (tool === 'crease' || tool === 'pinch') {     // draw the skin in towards the line; a groove also sinks it
      const sink = tool === 'crease' ? -sign * r * 0.075 * s : 0, pull = tool === 'crease' ? 0.25 * s : 0.15 * s;
      ids.forEach((i, k) => {
        const vx = p.x - pos[i * 3], vy = p.y - pos[i * 3 + 1], vz = p.z - pos[i * 3 + 2];
        const along = vx * n[0] + vy * n[1] + vz * n[2], w = ws[k];
        move(i, (vx - n[0] * along) * pull * w + n[0] * sink * w, (vy - n[1] * along) * pull * w + n[1] * sink * w,
             (vz - n[2] * along) * pull * w + n[2] * sink * w);
      });
    } else if (tool === 'layer') {                          // raise an even layer, never higher however often you go over it
      const h = sign * r * 0.12 * s;
      ids.forEach((i, k) => {
        const o0 = this.origin(i);
        const d = (pos[i * 3] - o0[0]) * n[0] + (pos[i * 3 + 1] - o0[1]) * n[1] + (pos[i * 3 + 2] - o0[2]) * n[2];
        const want = h * ws[k];
        if ((h > 0 && d < want) || (h < 0 && d > want)) { const t = (want - d) * 0.6; move(i, n[0] * t, n[1] * t, n[2] * t); }
      });
    } else if (tool === 'flatten' || tool === 'fill' || tool === 'shave') {
      ids.forEach((i, k) => {
        const d = planeD(i);
        if (tool === 'fill' && d > 0) return;               // fill only raises the dips
        if (tool === 'shave' && d < 0) return;              // shave only cuts the bumps
        const t = Math.min(1, s * 0.6 * ws[k]) * d;
        move(i, -n[0] * t, -n[1] * t, -n[2] * t);
      });
    } else if (tool === 'smooth' || tool === 'relax' || tool === 'polish') {
      const next = new Float32Array(ids.length * 3);
      ids.forEach((i, k) => {
        let ax = 0, ay = 0, az = 0, wsum = 0;
        for (const j of this.neighbours(i)) {
          let w = 1;
          if (tool === 'polish') {                          // keep crisp edges: neighbours facing another way count less
            const d = nrm[i * 3] * nrm[j * 3] + nrm[i * 3 + 1] * nrm[j * 3 + 1] + nrm[i * 3 + 2] * nrm[j * 3 + 2];
            w = Math.pow(Math.max(0, d), 8) + 1e-4;
          }
          ax += pos[j * 3] * w; ay += pos[j * 3 + 1] * w; az += pos[j * 3 + 2] * w; wsum += w;
        }
        let dx = ax / wsum - pos[i * 3], dy = ay / wsum - pos[i * 3 + 1], dz = az / wsum - pos[i * 3 + 2];
        if (tool === 'relax') {                             // only slide along the skin: even triangles, same shape
          const d = dx * nrm[i * 3] + dy * nrm[i * 3 + 1] + dz * nrm[i * 3 + 2];
          dx -= nrm[i * 3] * d; dy -= nrm[i * 3 + 1] * d; dz -= nrm[i * 3 + 2] * d;
        }
        const t = Math.min(1, s * 0.9 * ws[k]);
        next[k * 3] = pos[i * 3] + dx * t; next[k * 3 + 1] = pos[i * 3 + 1] + dy * t; next[k * 3 + 2] = pos[i * 3 + 2] + dz * t;
      });
      ids.forEach((i, k) => { pos[i * 3] = next[k * 3]; pos[i * 3 + 1] = next[k * 3 + 1]; pos[i * 3 + 2] = next[k * 3 + 2]; });
    } else if (tool === 'drag' || tool === 'nudge') {       // carry the clay along with the brush
      const d = o.delta || { x: 0, y: 0, z: 0 };
      let dx = d.x, dy = d.y, dz = d.z;
      if (tool === 'nudge') {
        const a = dx * n[0] + dy * n[1] + dz * n[2];
        dx = (dx - n[0] * a) * 0.6 * s; dy = (dy - n[1] * a) * 0.6 * s; dz = (dz - n[2] * a) * 0.6 * s;
      }
      ids.forEach((i, k) => move(i, dx * ws[k], dy * ws[k], dz * ws[k]));
      this.relaxAt(ids, ws, 0.5);                           // even out the triangles squashed in front of the brush
    } else if (tool === 'stamp') {
      const pat = STAMPS[o.stamp] || STAMPS.dot, depth = sign * r * 0.2 * s;
      let tx = o.dir ? o.dir.x : 1, ty = o.dir ? o.dir.y : 0, tz = o.dir ? o.dir.z : 0;
      const a0 = tx * n[0] + ty * n[1] + tz * n[2];
      tx -= n[0] * a0; ty -= n[1] * a0; tz -= n[2] * a0;
      let tl = Math.hypot(tx, ty, tz);
      if (tl < 1e-6) { tx = Math.abs(n[2]) < 0.9 ? -n[1] : 1; ty = Math.abs(n[2]) < 0.9 ? n[0] : 0; tz = 0; tl = Math.hypot(tx, ty, tz) || 1; }
      tx /= tl; ty /= tl; tz /= tl;
      const bx = n[1] * tz - n[2] * ty, by = n[2] * tx - n[0] * tz, bz = n[0] * ty - n[1] * tx;
      ids.forEach(i => {
        const vx = pos[i * 3] - p.x, vy = pos[i * 3 + 1] - p.y, vz = pos[i * 3 + 2] - p.z;
        const h = pat((vx * tx + vy * ty + vz * tz) / r, (vx * bx + vy * by + vz * bz) / r) * depth;
        if (h) move(i, n[0] * h, n[1] * h, n[2] * h);
      });
    }
    this.normalsAround(ids);
    return seed;
  }

  relaxAt(ids, ws, amount) {
    // slide points along the skin towards the middle of their neighbours: evener triangles, the same shape
    const pos = this.pos, nrm = this.nrm, next = new Float32Array(ids.length * 3);
    ids.forEach((i, k) => {
      let ax = 0, ay = 0, az = 0, c = 0;
      for (const j of this.neighbours(i)) { ax += pos[j * 3]; ay += pos[j * 3 + 1]; az += pos[j * 3 + 2]; c++; }
      let dx = ax / c - pos[i * 3], dy = ay / c - pos[i * 3 + 1], dz = az / c - pos[i * 3 + 2];
      const d = dx * nrm[i * 3] + dy * nrm[i * 3 + 1] + dz * nrm[i * 3 + 2];
      dx -= nrm[i * 3] * d; dy -= nrm[i * 3 + 1] * d; dz -= nrm[i * 3 + 2] * d;
      const t = amount * ws[k];
      next[k * 3] = pos[i * 3] + dx * t; next[k * 3 + 1] = pos[i * 3 + 1] + dy * t; next[k * 3 + 2] = pos[i * 3 + 2] + dz * t;
    });
    ids.forEach((i, k) => { pos[i * 3] = next[k * 3]; pos[i * 3 + 1] = next[k * 3 + 1]; pos[i * 3 + 2] = next[k * 3 + 2]; });
  }

  // grab: the points under the brush with how strongly each follows, and where they started
  grabSet(p, r, o = {}) {
    const seed = this.seedFor(p, r, o.seed ?? -1);
    const [ids, ts] = this.gather(p, r, { facing: o.facing, seed: o.connected ? seed : -1 });
    const fall = FALLOFF[o.fall] || FALLOFF.soft;
    for (const i of ids) this.touchV(i);
    return { ids, ws: ids.map((i, k) => fall(ts[k]) * (1 - this.mask[i])), keep: ids.map(i => 1 - this.mask[i]), from: ids.map(i => [this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]]), at: [p.x, p.y, p.z], reach: r };
  }

  moveSet(set, mv, elastic, r) { this.moveSets([[set, mv]], elastic, r); }

  moveSets(list, elastic, r) {
    // move grabbed sets ([[set, move], ...]) from where they started; where sets overlap (a mirrored pull near the
    // middle) their moves add up instead of one overwriting the other. Elastic spreads the pull smoothly far beyond the
    // brush, like stretching rubber (r: how soft the middle of the pull is).
    const pos = this.pos, acc = new Map();
    for (const [set, mv] of list) set.ids.forEach((i, k) => {
      const f = set.from[k];
      let ex, ey, ez;
      if (elastic) {
        const rx = f[0] - set.at[0], ry = f[1] - set.at[1], rz = f[2] - set.at[2];
        const e = r, d2 = rx * rx + ry * ry + rz * rz, re = Math.sqrt(d2 + e * e), nu = 0.4;
        const a = 1, b = a / (4 * (1 - nu)), scale = e / (1.5 * a - b);
        const k1 = ((a - b) / re + a * e * e / (2 * re * re * re)) * scale, k2 = b / (re * re * re) * scale;
        const rm = rx * mv.x + ry * mv.y + rz * mv.z;
        const u = Math.min(1, Math.sqrt(d2) / set.reach), fade = 1 - u * u * (3 - 2 * u);   // fade smoothly to nothing at the edge of the reach
        const keep = fade * (set.keep ? set.keep[k] : 1);
        ex = (k1 * mv.x + k2 * rx * rm) * keep; ey = (k1 * mv.y + k2 * ry * rm) * keep; ez = (k1 * mv.z + k2 * rz * rm) * keep;
      } else {
        const w = set.ws[k];
        ex = mv.x * w; ey = mv.y * w; ez = mv.z * w;
      }
      const s = acc.get(i);
      if (s) { s[0] += ex; s[1] += ey; s[2] += ez; } else acc.set(i, [ex, ey, ez, f]);
    });
    for (const [i, [ex, ey, ez, f]] of acc) { pos[i * 3] = f[0] + ex; pos[i * 3 + 1] = f[1] + ey; pos[i * 3 + 2] = f[2] + ez; }
    this.normalsAround(acc.keys());
  }

  // ------------------------------------------------------------------ shading that shows the form
  cavity() {
    // how hollow each point sits (positive in creases and dips, negative on ridges), from its neighbours along the edges
    const n = this.nV, out = new Float32Array(n), w = new Float32Array(n), p = this.pos, q = this.nrm, idx = this.idx;
    const add = (i, j) => {
      const dx = p[j * 3] - p[i * 3], dy = p[j * 3 + 1] - p[i * 3 + 1], dz = p[j * 3 + 2] - p[i * 3 + 2], l = Math.hypot(dx, dy, dz);
      if (l < 1e-9) return;
      out[i] += (q[i * 3] * dx + q[i * 3 + 1] * dy + q[i * 3 + 2] * dz) / l; w[i] += 1;
    };
    for (let f = 0; f < this.nF; f++) {
      const a = idx[f * 3], b = idx[f * 3 + 1], c = idx[f * 3 + 2];
      add(a, b); add(b, a); add(b, c); add(c, b); add(c, a); add(a, c);
    }
    for (let i = 0; i < n; i++) if (w[i]) out[i] /= w[i];
    return out;
  }

  // ------------------------------------------------------------------ moving the whole piece
  bounds() {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], p = this.pos;
    for (let i = 0; i < this.nV; i++) {
      if (!this.vf[i].length) continue;
      for (let k = 0; k < 3; k++) { const v = p[i * 3 + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    }
    return { lo, hi, mid: lo.map((v, k) => (v + hi[k]) / 2), size: lo.map((v, k) => hi[k] - v) };
  }

  transformAll(fn) {
    // move every point (fn(x, y, z) gives where it goes), as part of the stroke: moving, sizing or turning a piece
    const p = this.pos;
    for (let i = 0; i < this.nV; i++) {
      if (!this.vf[i].length) continue;
      this.touchV(i);
      const q = fn(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
      p[i * 3] = q[0]; p[i * 3 + 1] = q[1]; p[i * 3 + 2] = q[2];
    }
    this.allNormals();
  }

  // ------------------------------------------------------------------ the mask over the whole model
  maskAll(fn) {
    // set every point's protection to fn(i, mask now); returns how many points are protected afterwards
    let n = 0;
    for (let i = 0; i < this.nV; i++) {
      if (!this.vf[i].length) continue;
      const m = this.mask[i], v = Math.min(1, Math.max(0, fn(i, m)));
      if (v !== m) this.setMask(i, v);
      if (v > 0.5) n++;
    }
    return n;
  }

  maskNeighbours(how) {
    // soften (average with neighbours), grow (the most protected neighbour) or shrink (the least)
    const next = new Float32Array(this.nV), mk = this.mask;
    for (let i = 0; i < this.nV; i++) {
      if (!this.vf[i].length) continue;
      const nb = this.neighbours(i);
      let v = mk[i];
      if (how === 'soften') { let s = mk[i]; for (const j of nb) s += mk[j]; v = s / (nb.length + 1); }
      else if (how === 'grow') for (const j of nb) v = Math.max(v, mk[j]);
      else for (const j of nb) v = Math.min(v, mk[j]);
      next[i] = v;
    }
    return this.maskAll(i => next[i]);
  }

  protectedCount() {
    let n = 0;
    for (let i = 0; i < this.nV; i++) if (this.vf[i].length && this.mask[i] > 0.5) n++;
    return n;
  }

  piece(thick) {
    // a separate piece from the protected area: its own closed solid, the inside exactly on the skin (so it fits back on)
    // and the outside `thick` mm further out, joined round the edge. The edge follows the protection's halfway line
    // smoothly (triangles are cut where it crosses them), not the triangles' zigzag. null if nothing is protected.
    const idx = this.idx, pos = this.pos, nrm = this.nrm;
    let mk = this.mask;
    for (let round = 0; round < 2; round++) {               // a softened copy, so even a box's hard edge gives a smooth rim
      const s = new Float32Array(this.nV);
      for (let i = 0; i < this.nV; i++) {
        if (!this.vf[i].length) continue;
        const nb = this.neighbours(i);
        let sum = mk[i];
        for (const j of nb) sum += mk[j];
        s[i] = sum / (nb.length + 1);
      }
      mk = s;
    }
    const P = [], N = [], at = new Map();
    const add = (x, y, z, nx, ny, nz) => { P.push(x, y, z); const l = Math.hypot(nx, ny, nz) || 1; N.push(nx / l, ny / l, nz / l); return P.length / 3 - 1; };
    const corner = v => {
      const key = 'v' + v;
      if (!at.has(key)) at.set(key, add(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2], nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]));
      return at.get(key);
    };
    const cross = (a, b) => {                               // where the halfway line crosses edge a-b
      const key = 'e' + Math.min(a, b) + '_' + Math.max(a, b);
      if (!at.has(key)) {
        const t = (0.5 - mk[a]) / (mk[b] - mk[a]), q = k => pos[a * 3 + k] + (pos[b * 3 + k] - pos[a * 3 + k]) * t;
        const n = k => nrm[a * 3 + k] + (nrm[b * 3 + k] - nrm[a * 3 + k]) * t;
        at.set(key, add(q(0), q(1), q(2), n(0), n(1), n(2)));
      }
      return at.get(key);
    };
    const skin = [];
    for (let f = 0; f < this.nF; f++) {
      const v = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]], inside = v.map(i => mk[i] >= 0.5);
      if (!inside[0] && !inside[1] && !inside[2]) continue;
      const poly = [];
      for (let k = 0; k < 3; k++) {
        const a = v[k], b = v[(k + 1) % 3];
        if (inside[k]) poly.push(corner(a));
        if (inside[k] !== inside[(k + 1) % 3]) poly.push(cross(a, b));
      }
      for (let k = 1; k + 1 < poly.length; k++) skin.push(poly[0], poly[k], poly[k + 1]);
    }
    if (!skin.length) return null;
    const n = P.length / 3, out = new Float32Array(n * 6);
    out.set(P);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) out[(n + i) * 3 + k] = P[i * 3 + k] + N[i * 3 + k] * thick;
    const tris = [], edges = new Map();
    for (let s = 0; s < skin.length; s += 3) {
      const a = skin[s], b = skin[s + 1], c = skin[s + 2];
      if (a === b || b === c || a === c) continue;
      tris.push(n + a, n + b, n + c, a, c, b);             // outside facing out, inside facing in
      for (const [u, w] of [[a, b], [b, c], [c, a]]) {
        const key = Math.min(u, w) * 4194304 + Math.max(u, w);
        edges.set(key, edges.has(key) ? null : [u, w]);
      }
    }
    for (const e of edges.values()) if (e) {                // an edge with only one triangle: the rim, joined with a wall
      const [u, w] = e;
      tris.push(n + w, n + u, u, n + w, u, w);
    }
    return { pos: out, idx: Uint32Array.from(tris) };
  }

  // ------------------------------------------------------------------ saving and checking
  aliveFaces() { return this.nF; }

  compact() {
    // the skin with no unused points: { pos, idx } ready to save
    const map = new Int32Array(this.nV).fill(-1), idx = this.idx;
    let n = 0;
    for (let f = 0; f < this.nF * 3; f++) { const v = idx[f]; if (map[v] < 0) map[v] = n++; }
    const pos = new Float32Array(n * 3), out = new Uint32Array(this.nF * 3);
    for (let v = 0; v < this.nV; v++) if (map[v] >= 0) pos.set(this.pos.subarray(v * 3, v * 3 + 3), map[v] * 3);
    for (let f = 0; f < this.nF * 3; f++) out[f] = map[idx[f]];
    return { pos, idx: out };
  }

  problems() {
    // for the tests: every edge in exactly two triangles, running opposite ways; no squashed triangles; lists agree
    const out = [], seen = new Map(), idx = this.idx;
    for (let f = 0; f < this.nF; f++) {
      const t = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]];
      if (t[0] === t[1] || t[1] === t[2] || t[0] === t[2]) out.push(`triangle ${f} uses a point twice`);
      for (let k = 0; k < 3; k++) {
        const key = t[k] * 4194304 + t[(k + 1) % 3];
        if (seen.has(key)) out.push(`edge ${t[k]}-${t[(k + 1) % 3]} used twice the same way`);
        seen.set(key, f);
        if (!this.vf[t[k]].includes(f)) out.push(`point ${t[k]} doesn't know triangle ${f}`);
      }
    }
    for (const key of seen.keys()) {
      const a = Math.floor(key / 4194304), b = key % 4194304;
      if (!seen.has(b * 4194304 + a)) out.push(`edge ${a}-${b} has only one triangle`);
    }
    return out.slice(0, 20);
  }
}
