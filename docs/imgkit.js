// The filters of the imgkit Python package, for the browser. tests/web checks them against Python.
// A picture is { w, h, c, d }: width, height, channels (1 or 3) and a Float64Array of 0 to 255, row by row.
export const picture = (w, h, c, d = new Float64Array(w * h * c)) => ({ w, h, c, d });

// where an index outside the picture reads from
const FOLD = {
  reflect: (i, n) => {
    if (n === 1) return 0;
    const p = 2 * (n - 1);
    i = ((i % p) + p) % p;
    return i < n ? i : p - i;
  },
  edge: (i, n) => Math.max(0, Math.min(n - 1, i)),
  wrap: (i, n) => ((i % n) + n) % n,
  constant: (i, n) => (i < 0 || i >= n ? -1 : i),
};
const folds = (n, r, mode) => Int32Array.from({ length: n + 2 * r }, (_, i) => FOLD[mode](i - r, n));

// kernels are rows of numbers
export const KERNELS = {
  box: () => Array.from({ length: 3 }, () => [1 / 9, 1 / 9, 1 / 9]),
  sobelX: () => [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  sobelY: () => [
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
  ],
  laplacian: () => [
    [0, 1, 0],
    [1, -4, 1],
    [0, 1, 0],
  ],
  sharpen: (s = 1) => [
    [0, -s, 0],
    [-s, 1 + 4 * s, -s],
    [0, -s, 0],
  ],
  emboss: () => [
    [-2, -1, 0],
    [-1, 1, 1],
    [0, 1, 2],
  ],
  identity: () => [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ],
};
export const flip = (k) => [...k].reverse().map((r) => [...r].reverse());
export function gaussian1d(sigma) {
  const half = Math.ceil(3 * sigma);
  const line = Array.from({ length: 2 * half + 1 }, (_, i) => Math.exp(-((i - half) ** 2) / (2 * sigma ** 2)));
  const sum = line.reduce((a, b) => a + b, 0);
  return line.map((v) => v / sum);
}
export const outer = (a) => a.map((x) => a.map((y) => x * y));
// can the kernel be split into a row and a column? only when every row is a multiple of the same one
export function separable(k, by = 1e-10) {
  for (let i = 0; i < k.length; i++)
    for (let j = i + 1; j < k.length; j++)
      for (let a = 0; a < k[0].length; a++)
        for (let b = a + 1; b < k[0].length; b++)
          if (Math.abs(k[i][a] * k[j][b] - k[i][b] * k[j][a]) > by) return false;
  return true;
}

// slide the kernel over the picture without flipping it
export function correlate(p, k, mode = 'reflect') {
  const kh = k.length;
  const kw = k[0].length;
  if (!(kh % 2 && kw % 2)) throw new Error('the kernel must have odd sides');
  const { w, h, c, d } = p;
  const out = picture(w, h, c);
  const rh = kh >> 1;
  const rw = kw >> 1;
  const ys = folds(h, rh, mode);
  const xs = folds(w, rw, mode);
  const on = [];
  k.forEach((row, i) =>
    row.forEach((v, j) => {
      if (v) on.push([i, j, v]);
    }),
  );
  for (let y = 0, o = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let q = 0; q < c; q++, o++) {
        let s = 0;
        for (const [i, j, v] of on) {
          const yy = ys[y + i];
          const xx = xs[x + j];
          if (yy >= 0 && xx >= 0) s += v * d[(yy * w + xx) * c + q];
        }
        out.d[o] = s;
      }
  return out;
}
export const convolve = (p, k, mode) => correlate(p, flip(k), mode);
export function twoPass(p, line, mode = 'reflect') {
  const { w, h, c, d } = p;
  const n = line.length;
  const r = n >> 1;
  const xs = folds(w, r, mode);
  const ys = folds(h, r, mode);
  const mid = new Float64Array(d.length);
  const out = picture(w, h, c);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let q = 0; q < c; q++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += line[j] * d[(y * w + xs[x + j]) * c + q];
        mid[(y * w + x) * c + q] = s;
      }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let q = 0; q < c; q++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += line[j] * mid[(ys[y + j] * w + x) * c + q];
        out.d[(y * w + x) * c + q] = s;
      }
  return out;
}

export function gray(p) {
  if (p.c === 1) return p;
  const out = picture(p.w, p.h, 1);
  for (let i = 0; i < out.d.length; i++)
    out.d[i] = 0.2126 * p.d[i * 3] + 0.7152 * p.d[i * 3 + 1] + 0.0722 * p.d[i * 3 + 2];
  return out;
}
export const blur = (p, sigma = 1.5) => twoPass(p, gaussian1d(sigma));
export function median(p, size = 3) {
  const { w, h, c, d } = p;
  const r = size >> 1;
  const xs = folds(w, r, 'reflect');
  const ys = folds(h, r, 'reflect');
  const n = size * size;
  const mid = n >> 1;
  const box = new Float64Array(n);
  const out = picture(w, h, c);
  for (let y = 0, o = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let q = 0; q < c; q++, o++) {
        let m = 0;
        for (let i = 0; i < size; i++) {
          const row = ys[y + i] * w;
          for (let j = 0; j < size; j++) box[m++] = d[(row + xs[x + j]) * c + q];
        }
        let lo = 0;
        let hi = n - 1;
        while (lo < hi) {
          const pivot = box[mid];
          let i = lo;
          let j = hi;
          while (i <= j) {
            while (box[i] < pivot) i++;
            while (box[j] > pivot) j--;
            if (i <= j) {
              const t = box[i];
              box[i++] = box[j];
              box[j--] = t;
            }
          }
          if (j < mid) lo = i;
          if (mid < i) hi = j;
        }
        out.d[o] = box[mid];
      }
  return out;
}
export function gradients(p) {
  const g = gray(p);
  const gx = correlate(g, KERNELS.sobelX());
  const gy = correlate(g, KERNELS.sobelY());
  const size = picture(p.w, p.h, 1);
  const turn = picture(p.w, p.h, 1);
  for (let i = 0; i < g.d.length; i++) {
    size.d[i] = Math.hypot(gx.d[i], gy.d[i]);
    turn.d[i] = Math.atan2(gy.d[i], gx.d[i]);
  }
  return [size, turn];
}
export function sharpen(p, strength = 1) {
  const l = correlate(p, KERNELS.laplacian());
  const out = picture(p.w, p.h, p.c);
  for (let i = 0; i < l.d.length; i++) out.d[i] = Math.max(0, Math.min(255, p.d[i] - strength * l.d[i]));
  return out;
}

// numpy's histogram: 256 equal bins, the last one closed on both sides
export function histogram(values, lo, hi, bins = 256) {
  const edges = Array.from({ length: bins + 1 }, (_, i) => (i === bins ? hi : lo + i * ((hi - lo) / bins)));
  const counts = new Float64Array(bins);
  const k = bins / (hi - lo);
  for (const v of values) {
    if (v < lo || v > hi) continue;
    let i = Math.min(bins - 1, Math.floor((v - lo) * k));
    if (v < edges[i]) i--;
    else if (i !== bins - 1 && v >= edges[i + 1]) i++;
    counts[i]++;
  }
  return { counts, centres: edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2) };
}
// the cut that leaves the two groups furthest apart, from the middle of any tie
export function otsu(p) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of p.d) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const { counts, centres } = histogram(p.d, lo, hi + 1e-9);
  const total = p.d.length;
  if (Math.max(...counts) === total) return lo;
  let n = 0;
  let s = 0;
  const sums = Array.from(counts, (c, i) => [(n += c), (s += c * centres[i])]);
  const apart = sums.map(([a, x]) => (a > 0 && a < total ? a * (total - a) * (x / a - (s - x) / (total - a)) ** 2 : 0));
  const best = Math.max(...apart);
  const tied = [];
  apart.forEach((v, i) => {
    if (v >= best - 1e-12) tied.push(i);
  });
  return centres[tied[tied.length >> 1]];
}
export function threshold(p, level) {
  const cut = level ?? otsu(p);
  const out = picture(p.w, p.h, p.c);
  for (let i = 0; i < p.d.length; i++) out.d[i] = p.d[i] > cut ? 255 : 0;
  return out;
}
export function equalise(p) {
  const { counts, centres } = histogram(p.d, 0, 256);
  let n = 0;
  const run = Array.from(counts, (c) => (n += c));
  const low = run[0];
  const span = run.at(-1) - low || 1;
  const level = run.map((v) => ((v - low) / span) * 255);
  const out = picture(p.w, p.h, p.c);
  for (let i = 0; i < p.d.length; i++) {
    const x = p.d[i] - 0.5;
    const j = Math.floor(x);
    out.d[i] =
      x <= 0
        ? level[0]
        : x >= 255
          ? level[255]
          : level[j] + ((level[j + 1] - level[j]) / (centres[j + 1] - centres[j])) * (p.d[i] - centres[j]);
  }
  return out;
}

// keep a pixel only if it's the steepest of the three along its own slope
export function thin(size, turn) {
  const { w, h } = size;
  const out = picture(w, h, 1);
  const at = (y, x) => (y < 0 || x < 0 || y >= h || x >= w ? 0 : size.d[y * w + x]);
  for (let y = 0, i = 0; y < h; y++)
    for (let x = 0; x < w; x++, i++) {
      const a = ((((turn.d[i] * 180) / Math.PI) % 180) + 180) % 180;
      const [dy, dx] = a < 22.5 || a >= 157.5 ? [0, 1] : a < 67.5 ? [1, -1] : a < 112.5 ? [1, 0] : [1, 1];
      const m = size.d[i];
      if (m >= at(y + dy, x + dx) && m >= at(y - dy, x - dx)) out.d[i] = m;
    }
  return out;
}
// strong pixels, and any weaker ones joined to them
export function join(p, low, high) {
  const { w, h, d } = p;
  const out = picture(w, h, 1);
  const todo = [];
  for (let i = 0; i < d.length; i++)
    if (d[i] >= high) {
      out.d[i] = 255;
      todo.push(i);
    }
  while (todo.length) {
    const i = todo.pop();
    const y = Math.floor(i / w);
    const x = i % w;
    for (let a = -1; a < 2; a++)
      for (let b = -1; b < 2; b++) {
        const j = ((y + a + h) % h) * w + ((x + b + w) % w);
        if (!out.d[j] && d[j] >= low) {
          out.d[j] = 255;
          todo.push(j);
        }
      }
  }
  return out;
}
export function outline(p, sigma = 1.4, low = 0.1, high = 0.25) {
  const soft = blur(gray(p), sigma);
  const [size, turn] = gradients(soft);
  const ridge = thin(size, turn);
  let peak = 0;
  for (const v of ridge.d) if (v > peak) peak = v;
  peak ||= 1;
  return { soft, size, ridge, peak, edges: join(ridge, low * peak, high * peak) };
}
export const edges = (p, sigma, low, high) => outline(p, sigma, low, high).edges;

// salt and pepper, from a seed, so the same specks come back every time
export function speckle(p, share, seed = 7) {
  const out = picture(p.w, p.h, p.c, Float64Array.from(p.d));
  let s = seed;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < p.w * p.h; i++) {
    const r = rnd();
    if (r < share) for (let q = 0; q < p.c; q++) out.d[i * p.c + q] = r < share / 2 ? 255 : 0;
  }
  return out;
}
export const error = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.d.length; i++) s += Math.abs(a.d[i] - b.d[i]);
  return s / a.d.length;
};

// ── to and from the browser's own pixels ──
export function fromPixels({ width: w, height: h, data }) {
  const p = picture(w, h, 3);
  for (let i = 0, o = 0; i < data.length; i += 4) {
    p.d[o++] = data[i];
    p.d[o++] = data[i + 1];
    p.d[o++] = data[i + 2];
  }
  return p;
}
export function toPixels(p, data) {
  const n = p.w * p.h;
  for (let i = 0; i < n; i++) for (let q = 0; q < 3; q++) data[i * 4 + q] = Math.round(p.d[p.c === 1 ? i : i * 3 + q]);
  for (let i = 3; i < n * 4; i += 4) data[i] = 255;
  return data;
}

// ── a recipe: filters in order ──
export const STEPS = {
  gray: { name: 'Greyscale', run: (p) => gray(p), code: () => 'to_grayscale(image)' },
  blur: {
    name: 'Blur',
    run: (p, a) => blur(p, a.sigma),
    code: (a) => `blur(image, ${a.sigma})`,
    set: { sigma: { name: 'Softness', min: 0.5, max: 8, step: 0.5, at: 2 } },
  },
  median: {
    name: 'Remove specks',
    run: (p, a) => median(p, a.size),
    code: (a) => `median_filter(image, ${a.size})`,
    set: { size: { name: 'Window', min: 3, max: 9, step: 2, at: 3 } },
  },
  sharpen: {
    name: 'Sharpen',
    run: (p, a) => sharpen(p, a.strength),
    code: (a) => `sharpen_image(image, ${a.strength})`,
    set: { strength: { name: 'Strength', min: 0.2, max: 3, step: 0.2, at: 1 } },
  },
  equalise: { name: 'Spread the tones', run: (p) => equalise(gray(p)), code: () => 'equalise(to_grayscale(image))' },
  threshold: { name: 'Black and white', run: (p) => threshold(gray(p)), code: () => 'threshold(to_grayscale(image))' },
  edges: {
    name: 'Outline',
    run: (p, a) => edges(p, a.sigma, Math.min(a.low, a.high), a.high),
    code: (a) => `edges(image, sigma=${a.sigma}, low=${Math.min(a.low, a.high)}, high=${a.high})`,
    set: {
      sigma: { name: 'Softness first', min: 0.6, max: 4, step: 0.2, at: 1.4 },
      high: { name: 'Strong edge', min: 0.05, max: 0.7, step: 0.05, at: 0.25 },
      low: { name: 'Weak edge', min: 0.02, max: 0.5, step: 0.02, at: 0.1 },
    },
  },
  negative: {
    name: 'Negative',
    run: (p) =>
      picture(
        p.w,
        p.h,
        p.c,
        p.d.map((v) => 255 - v),
      ),
    code: () => '255 - image',
  },
  kernel: {
    name: 'Your 3 × 3',
    run: (p, a) => {
      const k = correlate(p, a.k);
      const mid = Math.abs(a.k.flat().reduce((x, y) => x + y, 0)) < 1e-9 ? 128 : 0;
      return picture(
        k.w,
        k.h,
        k.c,
        k.d.map((v) => Math.max(0, Math.min(255, v + mid))),
      );
    },
    code: (a) =>
      `correlate(image, np.array([${a.k.map((r) => `[${r.map((v) => +v.toFixed(4)).join(', ')}]`).join(', ')}]))${Math.abs(a.k.flat().reduce((x, y) => x + y, 0)) < 1e-9 ? ' + 128' : ''}`,
  },
};
export const cook = (p, recipe) => recipe.reduce((q, r) => STEPS[r.id].run(q, r.a || {}), p);
