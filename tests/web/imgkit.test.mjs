// The demo's filters against the Python package, on a crop of the demo's own pictures. Run with: node --test tests/web/*.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import {
  KERNELS,
  blur,
  cook,
  convolve,
  correlate,
  edges,
  equalise,
  error,
  fromPixels,
  gaussian1d,
  gradients,
  gray,
  median,
  otsu,
  outer,
  picture,
  separable,
  sharpen,
  speckle,
  STEPS,
  thin,
  threshold,
  toPixels,
  twoPass,
} from '../../docs/imgkit.js';

const want = JSON.parse(readFileSync(new URL('./expected.json', import.meta.url), 'utf8'));
const [w, h] = want.shape;
const crop = picture(w, h, 3, Float64Array.from(want.crop));
const noisy = picture(w, h, 3, Float64Array.from(want.noisy));
const g = gray(crop);
const close = (a, b, why, by = 2e-6) => assert.ok(Math.abs(a - b) <= by, `${why}: ${a} is not ${b}`);
const same = (got, name) => {
  assert.equal(Math.ceil(got.d.length / 7), want.results[name].length, name);
  want.results[name].forEach((v, i) => close(got.d[i * 7], v, `${name}[${i * 7}]`));
};
const five = Array.from({ length: 5 }, () => Array(5).fill(1 / 25));
const [size, turn] = gradients(blur(g, 1.4));

test('greyscale, blur and sharpen match', () => {
  same(g, 'gray');
  same(blur(crop, 2), 'blur');
  same(blur(crop, 6), 'wide');
  same(sharpen(crop, 1.4), 'sharpen');
});
test('the median matches at 3 and 5', () => {
  same(median(noisy, 3), 'median');
  same(median(noisy, 5), 'median5');
});
test('correlation and convolution match, and a Sobel changes sign between them', () => {
  same(correlate(crop, KERNELS.emboss()), 'emboss');
  same(convolve(crop, KERNELS.sobelX()), 'sobelFlipped');
  const a = correlate(crop, KERNELS.sobelX());
  const b = convolve(crop, KERNELS.sobelX());
  a.d.forEach((v, i) => close(v, -b.d[i], 'sign'));
});
test('all four ways of padding match', () => {
  for (const mode of ['reflect', 'edge', 'constant', 'wrap']) same(correlate(crop, five, mode), `pad-${mode}`);
});
test('every stage of the outline matches', () => {
  same(size, 'size');
  want.results.turn.forEach((v, i) => {
    if (size.d[i * 7] > 1e-6) close(turn.d[i * 7], v, `turn[${i * 7}]`);
  }); // where there's no slope there's no direction
  same(thin(size, turn), 'ridge');
  same(edges(crop, 1.4, 0.1, 0.25), 'edges');
});
test('tones match: Otsu’s cut, black and white, and equalising', () => {
  close(otsu(g), want.otsu[0], 'otsu');
  close(otsu(gray(noisy)), want.otsu[1], 'otsu noisy');
  close(
    otsu(
      picture(
        256,
        4,
        1,
        Float64Array.from({ length: 1024 }, (_, i) => i % 256),
      ),
    ),
    want.otsu[2],
    'otsu ramp',
  );
  same(threshold(g), 'threshold');
  same(equalise(g), 'equalise');
});
test('two small passes give the big one’s answer', () => {
  const line = gaussian1d(1.5);
  const a = twoPass(crop, line);
  const b = correlate(crop, outer(line));
  a.d.forEach((v, i) => close(v, b.d[i], 'pass', 1e-9));
  assert.ok(
    separable(KERNELS.box()) &&
      separable(KERNELS.sobelX()) &&
      separable(outer(line)) &&
      !separable(KERNELS.laplacian()) &&
      !separable(KERNELS.emboss()),
  );
});
test('a speck vanishes under a median and smears under a blur', () => {
  const field = picture(21, 21, 1, new Float64Array(441).fill(50));
  field.d[10 * 21 + 10] = 255;
  assert.equal(median(field, 3).d[220], 50);
  assert.ok(blur(field, 1).d[220] > 80);
  const bad = speckle(crop, 0.05);
  assert.ok(error(median(bad, 3), crop) < error(blur(bad, 1.5), crop));
  assert.deepEqual(speckle(crop, 0.05).d, bad.d);
});
test('a flat picture has no edges, tones or trouble', () => {
  const flat = picture(12, 12, 3, new Float64Array(432).fill(90));
  assert.ok(edges(flat).d.every((v) => v === 0 || v === 255));
  assert.ok(threshold(gray(flat)).d.every(Number.isFinite));
  assert.ok(equalise(gray(flat)).d.every(Number.isFinite));
});
test('recipes run in order, on one row of pixels too, and come back as bytes', () => {
  const all = Object.keys(STEPS).map((id) => ({
    id,
    a: {
      ...Object.fromEntries(Object.entries(STEPS[id].set || {}).map(([k, v]) => [k, v.at])),
      k: KERNELS.laplacian(),
    },
  }));
  for (const p of [crop, picture(9, 1, 3), picture(1, 9, 3)])
    for (const step of all) assert.ok(cook(p, [step]).d.every(Number.isFinite), step.id);
  const px = toPixels(cook(crop, [all[1], all[6]]), new Uint8ClampedArray(w * h * 4));
  assert.equal(px[3], 255);
  assert.equal(fromPixels({ width: w, height: h, data: px }).d.length, w * h * 3);
  assert.match(STEPS.edges.code({ sigma: 1.4, low: 0.3, high: 0.2 }), /low=0.2, high=0.2/);
});
