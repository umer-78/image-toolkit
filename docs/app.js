// The page: a darkroom with a stack of filters, one filter seen pixel by pixel, and four short experiments on the same picture.
import { $, h, clamp, still, css, onTheme, sharp, onResize, stage, tween, load as fetchData } from './viz.js';
import {
  KERNELS,
  STEPS,
  blur,
  cook,
  correlate,
  error,
  flip,
  fromPixels,
  gaussian1d,
  gray,
  histogram,
  median,
  otsu,
  outer,
  outline,
  picture,
  speckle,
  threshold,
  toPixels,
  twoPass,
} from './imgkit.js';
import { animate, spring } from './vendor/motion.js';

const phone = matchMedia('(max-width: 760px)').matches;
const n0 = (v) => Math.round(v).toLocaleString('en-US');
const say = (el, ...p) => $(el).replaceChildren(...p.filter((x) => x !== null && x !== false && x !== undefined));
const hit = (t) => h('mark', {}, t);
const seg = (el, items, get, set) => {
  const draw = () =>
    $(el).replaceChildren(
      ...items.map(([v, t]) =>
        h(
          'button',
          {
            type: 'button',
            'aria-pressed': String(get() === v),
            onclick: () => {
              set(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  draw();
  return draw;
};
function show(canvas, p) {
  if (canvas.width !== p.w) canvas.width = p.w;
  if (canvas.height !== p.h) canvas.height = p.h;
  const c = canvas.getContext('2d');
  const im = c.createImageData(p.w, p.h);
  toPixels(p, im.data);
  c.putImageData(im, 0, 0);
}
const small = (p, side) => {
  const k = Math.min(1, side / Math.max(p.w, p.h));
  if (k === 1) return p;
  const a = document.createElement('canvas');
  const b = document.createElement('canvas');
  show(a, p);
  b.width = Math.max(1, Math.round(p.w * k));
  b.height = Math.max(1, Math.round(p.h * k));
  const c = b.getContext('2d');
  c.imageSmoothingQuality = 'high';
  c.drawImage(a, 0, 0, b.width, b.height);
  return fromPixels(c.getImageData(0, 0, b.width, b.height));
};
async function read(blob, side = 640) {
  const im = await createImageBitmap(blob);
  const k = Math.min(1, side / Math.max(im.width, im.height));
  const cv = document.createElement('canvas');
  cv.width = Math.max(1, Math.round(im.width * k));
  cv.height = Math.max(1, Math.round(im.height * k));
  const c = cv.getContext('2d', { willReadFrequently: true });
  c.fillStyle = '#fff';
  c.fillRect(0, 0, cv.width, cv.height);
  c.imageSmoothingQuality = 'high';
  c.drawImage(im, 0, 0, cv.width, cv.height);
  return fromPixels(c.getImageData(0, 0, cv.width, cv.height));
}

// ── the hero shows the same picture and filters as the darkroom ──
const live = (globalThis.fxLive ||= {});
let heroReady;
live.ready = new Promise((r) => {
  heroReady = r;
});
live.point = (x, y) => {
  look.x = Math.round(x * state.pic.w);
  look.y = Math.round(y * state.pic.h);
  look.own = true;
  $('#grid').scrollIntoView({ behavior: still() ? 'instant' : 'smooth' });
  weigh();
};

// ── the picture everything on the page works on ──
const SOURCES = {
  still: ['Still life', 'still-life.png'],
  shapes: ['Shapes', 'shapes.png'],
  noisy: ['Specks', 'shapes-noisy.png'],
  flat: ['Washed out', 'low-contrast.png'],
};
const state = { source: 'still', name: 'still-life.png', pic: null, out: null, recipe: [], pick: 0 };
const watchers = []; // redraw jobs for the sections below, run when the picture changes and the section is near the screen
const watch = (el, fn) => {
  const w = { near: false, stale: true, fn };
  watchers.push(w);
  new IntersectionObserver(
    ([e]) => {
      w.near = e.isIntersecting;
      if (w.near && w.stale && state.pic) {
        w.stale = false;
        fn();
      }
    },
    { rootMargin: '400px' },
  ).observe($(el));
};
const changed = () =>
  watchers.forEach((w) => {
    w.stale = true;
    if (w.near) {
      w.stale = false;
      w.fn();
    }
  });
const problem = (t) => {
  $('#problem').hidden = !t;
  $('#problem').textContent = t || '';
};
async function take(id) {
  stopCam();
  state.source = id;
  state.name = SOURCES[id][1];
  drawSources();
  state.pic = await read(await fetchData(`data/${SOURCES[id][1]}`, 'blob'));
  problem('');
  develop();
  changed();
}
async function own(file) {
  if (!file) return;
  try {
    const p = await read(file);
    stopCam();
    state.source = 'own';
    state.name = file.name;
    state.pic = p;
    problem('');
    drawSources();
    develop();
    changed();
  } catch {
    problem('I couldn’t open that file as a picture. JPEG, PNG and WebP all work.');
  }
}

const drawSources = () =>
  $('#sources').replaceChildren(
    ...Object.entries(SOURCES).map(([id, [t]]) =>
      h('button', { type: 'button', 'aria-pressed': String(state.source === id), onclick: () => take(id) }, t),
    ),
    h('label', { class: `btn${state.source === 'own' ? ' on' : ''}`, for: 'file' }, 'Your photo'),
    h('input', { type: 'file', id: 'file', accept: 'image/*', onchange: (e) => own(e.target.files[0]) }),
    h(
      'button',
      { type: 'button', 'aria-pressed': String(state.source === 'cam'), onclick: startCam },
      state.source === 'cam' ? 'Freeze the camera' : 'Your camera',
    ),
  );

// ── the recipe ──
const fresh = (id, a = {}) => ({
  id,
  a: {
    ...Object.fromEntries(Object.entries(STEPS[id].set || {}).map(([k, v]) => [k, v.at])),
    ...(id === 'kernel' ? { k: kernel() } : {}),
    ...a,
  },
});
const RECIPES = {
  'Pencil outline': [
    ['median', {}],
    ['edges', {}],
    ['negative', {}],
  ],
  'Clean up specks': [
    ['median', { size: 3 }],
    ['sharpen', { strength: 0.6 }],
  ],
  Photocopy: [
    ['blur', { sigma: 1 }],
    ['threshold', {}],
  ],
  'Rescue a washed-out photo': [
    ['blur', { sigma: 1 }],
    ['equalise', {}],
  ],
  'Soft focus': [['blur', { sigma: 4 }]],
};
let queued = 0;
const develop = () => {
  cancelAnimationFrame(queued);
  queued = requestAnimationFrame(now);
};
function now() {
  if (!state.pic) return;
  const t = performance.now();
  state.out = cook(state.pic, state.recipe);
  const ms = performance.now() - t;
  if (state.source !== 'cam') {
    const side = phone ? 54 : 84;
    live.pics = { before: small(state.pic, side), after: small(state.out, side) };
    heroReady();
  }
  $('#hSize').textContent = `${state.pic.w}×${state.pic.h}`;
  $('#hSteps').textContent = state.recipe.length;
  $('#hMs').textContent = ms < 1 ? 'under 1 ms' : `${n0(ms)} ms`;
  show($('#before'), state.pic);
  show($('#after'), state.out);
  $('#print').style.setProperty('--ratio', `${state.pic.w} / ${state.pic.h}`);
  $('#print').style.setProperty('--tall', state.pic.w / state.pic.h);
  $('#printSays').textContent =
    state.source === 'cam'
      ? `Live from your camera, ${Math.max(1, Math.round(1000 / Math.max(ms, 16)))} pictures a second. Nothing is recorded or sent.`
      : `${state.pic.w} × ${state.pic.h} pixels${state.recipe.length ? `, done in ${ms < 1 ? 'under 1' : n0(ms)} ms on your device` : ''}.${state.source === 'own' ? ' Your photo stays in this browser.' : ''}`;
  $('#code').textContent =
    `from imgkit import ${[...new Set(['read', 'write', ...state.recipe.map((r) => STEPS[r.id].code(r.a).match(/^(\w+)\(/)?.[1]).filter(Boolean), ...(state.recipe.some((r) => /to_grayscale/.test(STEPS[r.id].code(r.a))) ? ['to_grayscale'] : [])])].join(', ')}\n${state.recipe.some((r) => r.id === 'kernel') ? 'import numpy as np\n' : ''}\nimage = read("${state.source === 'cam' ? 'camera.png' : state.name.replace(/["\\]/g, '')}")\n${state.recipe.map((r) => `image = ${STEPS[r.id].code(r.a)}\n`).join('')}write(image, "result.png")`;
}
function drawSteps(added) {
  $('#noSteps').hidden = !!state.recipe.length;
  $('#steps').replaceChildren(
    ...state.recipe.map((r, i) => {
      const s = STEPS[r.id];
      const move = (d) => {
        const [x] = state.recipe.splice(i, 1);
        state.recipe.splice(i + d, 0, x);
        drawSteps();
        develop();
        $('#steps').children[i + d]?.querySelector('button')?.focus();
      };
      return h(
        'li',
        {},
        h(
          'div',
          { class: 'step-top' },
          h('b', {}, s.name),
          h(
            'span',
            {},
            i > 0 &&
              h(
                'button',
                { type: 'button', class: 'icon', 'aria-label': `Move ${s.name} earlier`, onclick: () => move(-1) },
                '↑',
              ),
            i < state.recipe.length - 1 &&
              h(
                'button',
                { type: 'button', class: 'icon', 'aria-label': `Move ${s.name} later`, onclick: () => move(1) },
                '↓',
              ),
            h(
              'button',
              {
                type: 'button',
                class: 'icon',
                'aria-label': `Remove ${s.name}`,
                onclick: () => {
                  state.recipe.splice(i, 1);
                  drawSteps();
                  develop();
                },
              },
              '×',
            ),
          ),
        ),
        ...Object.entries(s.set || {}).map(([k, v]) => {
          const out = h('output', {}, String(r.a[k]));
          const id = `s${i}${k}`;
          return h(
            'div',
            { class: 'field' },
            h('label', { for: id }, `${v.name} `, out),
            h('input', {
              type: 'range',
              id,
              min: v.min,
              max: v.max,
              step: v.step,
              value: String(r.a[k]),
              oninput: (e) => {
                r.a[k] = Number(e.target.value);
                out.textContent = e.target.value;
                develop();
              },
            }),
          );
        }),
      );
    }),
  );
  if (added !== undefined && !still()) {
    const li = $('#steps').children[added];
    if (li)
      animate(
        li,
        { opacity: [0, 1], transform: ['translateY(-10px)', 'none'] },
        { type: spring, bounce: 0.3, duration: 0.4 },
      );
  }
}
$('#adders').replaceChildren(
  ...Object.entries(STEPS)
    .filter(([id]) => id !== 'kernel')
    .map(([id, s]) =>
      h(
        'button',
        {
          type: 'button',
          onclick: () => {
            state.recipe.push(fresh(id));
            drawSteps(state.recipe.length - 1);
            develop();
          },
        },
        h('span', { 'aria-hidden': 'true' }, '+ '),
        s.name,
      ),
    ),
);
let recipeName = '';
const useRecipe = (k) => {
  state.recipe = RECIPES[k].map(([id, a]) => fresh(id, a));
  drawSteps();
  if ({ 'Clean up specks': 'noisy', 'Rescue a washed-out photo': 'flat' }[k] && SOURCES[state.source])
    take({ 'Clean up specks': 'noisy', 'Rescue a washed-out photo': 'flat' }[k]);
  else develop();
};
const drawRecipes = seg(
  '#recipes',
  Object.keys(RECIPES).map((k) => [k, k]),
  () => recipeName,
  useRecipe,
);
$('#hActs').replaceChildren(
  ...['Pencil outline', 'Photocopy', 'Soft focus', 'Clean up specks'].map((k) =>
    h(
      'button',
      {
        type: 'button',
        class: 'fx-act',
        onclick: () => {
          recipeName = k;
          if (k !== 'Clean up specks' && state.source === 'noisy') {
            state.source = '';
            take('still');
          }
          useRecipe(k);
          drawRecipes();
          recipeName = '';
        },
      },
      k,
    ),
  ),
);
$('#split').addEventListener('input', (e) => $('#print').style.setProperty('--at', `${e.target.value}%`));
$('#save').addEventListener('click', () =>
  $('#after').toBlob((b) => {
    const a = h('a', { href: URL.createObjectURL(b), download: 'result.png' });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }),
);
$('#copy').addEventListener('click', async (e) => {
  try {
    await navigator.clipboard.writeText($('#code').textContent);
    e.target.textContent = 'Copied';
  } catch {
    e.target.textContent = 'Select the code to copy it';
  }
  setTimeout(() => {
    e.target.textContent = 'Copy';
  }, 1800);
});
const box = $('#print');
box.addEventListener('dragover', (e) => {
  e.preventDefault();
  box.classList.add('over');
});
box.addEventListener('dragleave', () => box.classList.remove('over'));
box.addEventListener('drop', (e) => {
  e.preventDefault();
  box.classList.remove('over');
  own(e.dataTransfer.files[0]);
});
addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/'));
  if (f) own(f);
});

// ── the camera: only after a press, stopped when it's off the screen or another picture is chosen ──
let cam = null;
async function startCam() {
  if (cam) {
    stopCam();
    state.source = 'own';
    state.name = 'camera.png';
    drawSources();
    develop();
    changed();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    problem('This browser doesn’t offer its camera to web pages.');
    return;
  }
  try {
    cam = await navigator.mediaDevices.getUserMedia({
      video: { width: 480, height: 360, facingMode: 'environment' },
      audio: false,
    });
  } catch {
    cam = null;
    problem('The camera didn’t start. If you’d like to use it, allow it for this site and try again.');
    return;
  }
  problem('');
  const v = $('#cam');
  v.srcObject = cam;
  await v.play();
  state.source = 'cam';
  if (!state.recipe.length) {
    state.recipe = [fresh('edges')];
    drawSteps(0);
  }
  drawSources();
  const cv = document.createElement('canvas');
  const c = cv.getContext('2d', { willReadFrequently: true });
  const live = cam;
  const loop = () => {
    if (cam !== live) return;
    if (!document.hidden && v.videoWidth) {
      const k = Math.min(1, 400 / v.videoWidth);
      cv.width = Math.round(v.videoWidth * k);
      cv.height = Math.round(v.videoHeight * k);
      c.drawImage(v, 0, 0, cv.width, cv.height);
      state.pic = fromPixels(c.getImageData(0, 0, cv.width, cv.height));
      now();
    }
    setTimeout(() => requestAnimationFrame(loop), 30);
  };
  loop();
}
function stopCam() {
  cam?.getTracks().forEach((t) => t.stop());
  cam = null;
  $('#cam').srcObject = null;
}
addEventListener('pagehide', stopCam);
new IntersectionObserver(([e]) => {
  if (!e.isIntersecting && cam) startCam();
}).observe(box);

// ── one filter, nine weights ──
const N = 15;
const look = { k: KERNELS.box(), name: 'box', x: 188, y: 236, flip: false, version: 0, at: 0, hold: 0 };
function kernel() {
  return (look.flip ? flip(look.k) : look.k).map((r) => [...r]);
}
const PRESETS = {
  box: ['Soften', KERNELS.box],
  sharpen: ['Sharpen', () => KERNELS.sharpen(1)],
  sobelX: ['Edges, left to right', KERNELS.sobelX],
  sobelY: ['Edges, top to bottom', KERNELS.sobelY],
  laplacian: ['Edges, all round', KERNELS.laplacian],
  emboss: ['Emboss', KERNELS.emboss],
  identity: ['Do nothing', KERNELS.identity],
};
const round = (v) => +v.toFixed(3);
const total = (k) => k.flat().reduce((a, b) => a + b, 0);
const lift = (k) => (Math.abs(total(k)) < 1e-9 ? 128 : 0);
const drawPresets = seg(
  '#presets',
  Object.entries(PRESETS).map(([id, [t]]) => [id, t]),
  () => look.name,
  (id) => {
    look.k = PRESETS[id][1]();
    look.name = id;
    drawNine();
    weigh();
  },
);
const drawNine = () =>
  $('#nine').replaceChildren(
    ...look.k.flatMap((row, i) =>
      row.map((v, j) =>
        h('input', {
          type: 'number',
          step: '0.1',
          value: String(round(v)),
          'aria-label': `Row ${i + 1}, column ${j + 1}`,
          oninput: (e) => {
            const x = Number(e.target.value);
            look.k[i][j] = e.target.value !== '' && Number.isFinite(x) ? clamp(x, -99, 99) : 0;
            look.name = '';
            drawPresets();
            weigh();
          },
        }),
      ),
    ),
  );
let patch = null;
function weigh() {
  const p = state.pic;
  if (!p) return;
  const k = kernel();
  const s = total(k);
  const half = N >> 1;
  look.x = clamp(look.x, 0, p.w - 1);
  look.y = clamp(look.y, 0, p.h - 1);
  const x0 = clamp(look.x - half, 0, Math.max(0, p.w - N));
  const y0 = clamp(look.y - half, 0, Math.max(0, p.h - N));
  const cells = [];
  const done = [];
  const g = gray(p);
  const cw = Math.min(N, p.w);
  const ch = Math.min(N, p.h);
  // one pixel of margin all round, so the window always has nine real neighbours
  const src = picture(cw + 2, ch + 2, 1);
  const col = [];
  const at = (x, y) => {
    const q = (v, n) => (v < 0 ? Math.min(-v, n - 1) : v >= n ? Math.max(0, 2 * n - 2 - v) : v);
    return q(y, p.h) * p.w + q(x, p.w);
  };
  for (let y = 0; y < ch + 2; y++)
    for (let x = 0; x < cw + 2; x++) src.d[y * (cw + 2) + x] = g.d[at(x0 + x - 1, y0 + y - 1)];
  const res = correlate(src, k);
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const i = at(x0 + x, y0 + y);
      cells.push(src.d[(y + 1) * (cw + 2) + x + 1]);
      done.push(res.d[(y + 1) * (cw + 2) + x + 1]);
      col.push(p.c === 3 ? [p.d[i * 3], p.d[i * 3 + 1], p.d[i * 3 + 2]] : [p.d[i], p.d[i], p.d[i]]);
    }
  patch = { w: cw, h: ch, cells, done, col, src, k, mid: lift(k), x0, y0 };
  look.version++;
  look.at = 0;
  look.hold = 0;
  drawWhole(k);
  mark();
  say(
    '#kernelSays',
    ...(look.name === 'identity'
      ? ['One in the middle and zeros around it copies each pixel as it is.']
      : Math.abs(s) < 1e-9
        ? [
            'These add up to zero, so flat areas cancel out and ',
            hit('only changes survive'),
            '. No change is drawn as mid-grey.',
          ]
        : Math.abs(s - 1) < 0.005
          ? ['These add up to one, so ', hit('the picture keeps its brightness'), '.']
          : [
              `These add up to ${round(s)}, so the picture gets `,
              hit(s > 1 ? 'brighter' : s > 0 ? 'darker' : 'mostly black'),
              '.',
            ]),
  );
  const f = flip(look.k);
  const same = f.every((r, i) => r.every((v, j) => Math.abs(v - look.k[i][j]) < 1e-9));
  const minus = f.every((r, i) => r.every((v, j) => Math.abs(v + look.k[i][j]) < 1e-9));
  $('#flipSays').textContent = same
    ? 'It changes nothing here, because these nine read the same upside down. Try one of the edge filters.'
    : minus
      ? 'Every result changes sign here: brightening edges become darkening ones. Strictly, only the turned version is called convolution. Most libraries skip the turn, and that’s how a gradient ends up pointing backwards.'
      : 'These nine read differently upside down, so the result changes.';
}
function drawWhole(k) {
  show($('#whole'), cook(small(state.pic, 360), [{ id: 'kernel', a: { k } }]));
}
function mark() {
  const p = state.pic;
  const s = $('#spot');
  if ($('#mini').width !== Math.min(p.w, 360) || mark.of !== p) {
    show($('#mini'), small(p, 360));
    mark.of = p;
  }
  const w = Math.max(5, (N / p.w) * 100);
  s.style.width = `${w}%`;
  s.style.aspectRatio = '1';
  s.style.left = `${clamp((look.x / p.w) * 100, w / 2, 100 - w / 2)}%`;
  s.style.top = `${clamp((look.y / p.h) * 100, 3, 97)}%`;
}
const finder = $('#finder');
let dragging = false;
const point = (e) => {
  const r = finder.getBoundingClientRect();
  look.x = Math.round(clamp((e.clientX - r.left) / r.width, 0, 1) * (state.pic.w - 1));
  look.y = Math.round(clamp((e.clientY - r.top) / r.height, 0, 1) * (state.pic.h - 1));
  weigh();
};
finder.addEventListener('pointerdown', (e) => {
  dragging = true;
  finder.setPointerCapture(e.pointerId);
  point(e);
});
finder.addEventListener('pointermove', (e) => {
  if (dragging) point(e);
});
finder.addEventListener('pointerup', () => {
  dragging = false;
});
finder.addEventListener('pointercancel', () => {
  dragging = false;
});
$('#spot').addEventListener('keydown', (e) => {
  const d = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, -6], ArrowDown: [0, 6] }[e.key];
  if (!d) return;
  e.preventDefault();
  look.x += d[0];
  look.y += d[1];
  weigh();
});
$('#flip').addEventListener('change', (e) => {
  look.flip = e.target.checked;
  weigh();
});
$('#use').addEventListener('click', () => {
  state.recipe.push(fresh('kernel'));
  drawSteps(state.recipe.length - 1);
  develop();
  $('#darkroom').scrollIntoView({ behavior: still() ? 'instant' : 'smooth' });
});
function sum(i) {
  const { w, k, src, done, mid } = patch;
  const x = i % w;
  const y = Math.floor(i / w);
  const parts = [];
  k.forEach((row, a) =>
    row.forEach((v, b) => {
      if (v) parts.push([src.d[(y + a) * (w + 2) + x + b], v]);
    }),
  );
  const even = parts.every(([, v]) => Math.abs(v - parts[0][1]) < 1e-9) && parts.length > 2;
  say(
    '#sum',
    even
      ? `(${parts.map(([p]) => n0(p)).join(' + ')}) × ${round(parts[0][1])} = `
      : `${parts.map(([p, v], j) => `${j ? (v < 0 ? ' − ' : ' + ') : v < 0 ? '−' : ''}${n0(p)}${Math.abs(v) === 1 ? '' : ` × ${round(Math.abs(v))}`}`).join('') || '0'} = `,
    hit(n0(done[i])),
    mid ? ', drawn on top of mid-grey' : done[i] < 0 || done[i] > 255 ? `, drawn as ${done[i] < 0 ? 0 : 255}` : null,
  );
}
let scan3d;
const makeScan = () =>
  stage(
    $('#scan'),
    ({ THREE, root, colour, label }) => {
      const step = 0.36;
      const gap = phone ? 0 : 3.5;
      const B = phone ? 3.4 : 0;
      const box = new THREE.BoxGeometry(step * 0.92, 1, step * 0.92);
      const m = new THREE.Matrix4();
      const q = new THREE.Quaternion();
      const pos = new THREE.Vector3();
      const sz = new THREE.Vector3();
      const tone = new THREE.Color();
      const ink = colour('--w-ink');
      const accent = colour('--accent');
      const mesh = () => {
        const x = new THREE.InstancedMesh(box, new THREE.MeshLambertMaterial({ color: 0xffffff }), N * N);
        x.frustumCulled = false;
        root.add(x);
        return x;
      };
      const from = mesh();
      const to = mesh();
      const frame = new THREE.Group();
      root.add(frame);
      // the nine weights: glass tiles hanging over the pixels
      const tiles = Array.from({ length: 9 }, (_, i) => {
        const t = new THREE.Mesh(
          new THREE.BoxGeometry(step * 0.96, 0.05, step * 0.96),
          new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.62, color: accent }),
        );
        t.position.set(((i % 3) - 1) * step, 0, (Math.floor(i / 3) - 1) * step);
        frame.add(t);
        return t;
      });
      const beam = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.02, 1, 8),
        new THREE.MeshBasicMaterial({ color: accent }),
      );
      root.add(beam);
      const tags = [label('Before', 'soft'), label('After', 'soft')];
      const X = (i, side) => (i - (patch?.w - 1) / 2) * step + side * gap;
      const Z = (j, side) => (j - (patch?.h - 1) / 2) * step + side * B;
      const tall = (v) => 0.06 + (clamp(v, 0, 255) / 255) * 1.7;
      const bright = (r, g, b) =>
        tone.setRGB(clamp(r, 0, 255) / 255, clamp(g, 0, 255) / 255, clamp(b, 0, 255) / 255, THREE.SRGBColorSpace);
      let seen = -1;
      let spoken = -1;
      let filled = 0;
      const place = (mesh, i, side, v) => {
        const t = tall(v);
        const x = i % patch.w;
        const y = Math.floor(i / patch.w);
        m.compose(pos.set(X(x, side), t / 2, Z(y, side)), q, sz.set(1, t, 1));
        mesh.setMatrixAt(i, m);
      };
      root.position.y = -0.5;
      return {
        frame(t, dt) {
          if (!patch) return false;
          const n = patch.w * patch.h;
          if (seen !== look.version) {
            seen = look.version;
            filled = 0;
            spoken = -1;
            from.count = to.count = n;
            for (let i = 0; i < n; i++) {
              place(from, i, -1, patch.cells[i]);
              from.setColorAt(i, bright(...patch.col[i]));
              m.compose(pos.set(X(i % patch.w, 1), 0.01, Z(Math.floor(i / patch.w), 1)), q, sz.set(1, 0.02, 1));
              to.setMatrixAt(i, m);
              to.setColorAt(i, tone.copy(ink).lerp(colour('--w-panel'), 0.7));
            }
            from.instanceMatrix.needsUpdate = from.instanceColor.needsUpdate = true;
            tags[0].set(X(0, -1), 0.1, Z(patch.h - 1, -1) + 0.55);
            tags[1].set(X(0, 1), 0.1, Z(patch.h - 1, 1) + 0.55);
            tiles.forEach((tile, i) => {
              const v = patch.k[Math.floor(i / 3)][i % 3];
              tile.material.color.copy(v < 0 ? ink : accent);
              tile.material.opacity = v
                ? 0.35 + 0.5 * Math.min(1, Math.abs(v) / Math.max(...patch.k.flat().map(Math.abs)))
                : 0.1;
            });
          }
          if (still()) look.at = Math.floor(n * 0.52);
          else if (look.hold <= 0) {
            look.at += dt * 34;
            if (look.at >= n - 1) {
              look.at = n - 1;
              look.end = (look.end ?? 0) + dt;
              if (look.end > 3) {
                look.at = 0;
                look.end = 0;
                seen = -1;
              }
            }
          } else look.hold -= dt;
          const i = Math.floor(look.at);
          const upTo = still() ? n - 1 : i;
          for (; filled <= upTo; filled++) {
            const v = patch.done[filled] + patch.mid;
            place(to, filled, 1, v);
            to.setColorAt(filled, bright(v, v, v));
          }
          to.instanceMatrix.needsUpdate = to.instanceColor.needsUpdate = true;
          const x = i % patch.w;
          const y = Math.floor(i / patch.w);
          const top = 2.05;
          frame.position.set(X(x, -1), top, Z(y, -1));
          const a = new THREE.Vector3(X(x, -1), top, Z(y, -1));
          const b = new THREE.Vector3(X(x, 1), tall(patch.done[i] + patch.mid) + 0.02, Z(y, 1));
          const d = b.clone().sub(a);
          beam.position.copy(a).addScaledVector(d, 0.5);
          beam.scale.y = d.length();
          beam.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
          if (Math.abs(i - spoken) > 7 || spoken < 0 || i === n - 1) {
            spoken = i;
            sum(i);
          }
          return true;
        },
        pick(ray, e, what) {
          if (!ray || what !== 'click' || !patch) return;
          const a = ray.intersectObject(from)[0];
          if (a) {
            look.at = a.instanceId;
            look.hold = 4;
            if (filled > a.instanceId) spoken = -1;
          }
        },
      };
    },
    {
      distance: phone ? 13.5 : 11.6,
      pitch: 0.72,
      yaw: -0.28,
      minPitch: 0.2,
      maxPitch: 1.4,
      sway: 0.05,
      fov: 34,
      lift: 0.02,
    },
  );

// ── the outline, step by step ──
let traced = null;
let step = 3;
const TRACE = [
  ['Soften', 'soft', () => ['A light blur first, so ', hit('grain doesn’t count as an edge'), '.']],
  [
    'Measure the slope',
    'size',
    () => ['How fast the brightness changes at each pixel. ', hit('Every edge is a wide band'), ' at this point.'],
  ],
  [
    'Thin it',
    'ridge',
    (t) => [
      'Keep a pixel only if it’s the steepest along its own slope. ',
      hit(`${n0(t.wide)} pixels down to ${n0(t.slim)}`),
      '.',
    ],
  ],
  [
    'Join it up',
    'edges',
    (t) => [
      'Strong edges stay. Weak ones stay only if they touch a strong one, which ',
      hit(`saved ${n0(t.saved)} faint pixels`),
      ` and dropped ${n0(t.lost)}.`,
    ],
  ],
];
function drawTrace() {
  const low = Number($('#lo').value) / 100;
  const high = Number($('#hi').value) / 100;
  const sigma = Number($('#soft').value);
  const p = small(state.pic, 480);
  const t = outline(p, sigma, Math.min(low, high), high);
  const n = (d, f) => d.reduce((s, v) => s + (f(v) ? 1 : 0), 0);
  const lo = Math.min(low, high) * t.peak;
  const hi = high * t.peak;
  const on = n(t.edges.d, (v) => v > 0);
  const strong = n(t.ridge.d, (v) => v >= hi);
  const weak = n(t.ridge.d, (v) => v >= lo && v < hi);
  $('#softV').textContent = sigma;
  $('#hiV').textContent = `${n0(high * 100)}%`;
  $('#loV').textContent = `${n0(Math.min(low, high) * 100)}%`;
  const bright = (q) =>
    picture(
      q.w,
      q.h,
      1,
      q.d.map((v) => Math.min(255, (v / t.peak) * 255 * 1.6)),
    );
  traced = {
    soft: t.soft,
    size: bright(t.size),
    ridge: bright(t.ridge),
    edges: t.edges,
    wide: n(t.size.d, (v) => v >= lo),
    slim: strong + weak,
    saved: on - strong,
    lost: weak - (on - strong),
  };
  if (!$('#four').children.length)
    $('#four').replaceChildren(
      ...TRACE.map(([t], i) =>
        h(
          'button',
          {
            type: 'button',
            onclick: () => {
              step = i;
              stepView();
            },
          },
          h('canvas', { 'aria-hidden': 'true' }),
          h('b', {}, `${i + 1}. ${t}`),
        ),
      ),
    );
  TRACE.forEach(([, k], i) => show($('#four').children[i].firstChild, traced[k]));
  stepView();
}
function stepView() {
  [...$('#four').children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === step)));
  show($('#stepBig'), traced[TRACE[step][1]]);
  say('#stepSays', ...TRACE[step][2](traced));
}
for (const id of ['lo', 'hi', 'soft'])
  $(`#${id}`).addEventListener('input', () => {
    cancelAnimationFrame(drawTrace.q);
    drawTrace.q = requestAnimationFrame(drawTrace);
  });

// ── specks ──
function drawSpecks() {
  const p = small(state.pic, 360);
  const share = Number($('#salt').value) / 100;
  const bad = speckle(p, share);
  const size = share > 0.25 ? 5 : 3;
  const fixes = [
    ['Damaged', bad],
    ['Blurred', blur(bad, 1.5)],
    [`Median, ${size} × ${size}`, median(bad, size)],
  ];
  const off = fixes.map(([, q]) => error(q, p));
  $('#saltV').textContent = `${n0(share * 100)}%`;
  if (!$('#three').children.length)
    $('#three').replaceChildren(
      ...fixes.map(() => h('figure', {}, h('canvas', { role: 'img' }), h('figcaption', {}, h('b', {}), h('span', {})))),
    );
  fixes.forEach(([t, q], i) => {
    const f = $('#three').children[i];
    show(f.firstChild, q);
    f.firstChild.setAttribute('aria-label', `The picture, ${t.toLowerCase()}`);
    f.querySelector('b').textContent = t;
    f.querySelector('span').textContent = `off by ${off[i].toFixed(1)} a pixel`;
  });
  const k = off[1] / off[2];
  say(
    '#saltSays',
    ...(k > 1.15
      ? ['The median lands ', hit(`${k.toFixed(1)} times closer`), ' to the original than the blur does.']
      : k < 0.87
        ? ['The blur is closer this time. ', hit('This picture has fine grain'), ', and a median flattens that too.']
        : ['It’s nearly a tie. ', hit('With this much damage or grain'), ', the neighbours can’t be trusted either.']),
  );
}
$('#salt').addEventListener('input', () => {
  cancelAnimationFrame(drawSpecks.q);
  drawSpecks.q = requestAnimationFrame(drawSpecks);
});

// ── the cut ──
let tone = null;
function drawTones(keep) {
  const g = gray(small(state.pic, 480));
  tone = { g, best: otsu(g), counts: histogram(g.d, 0, 256).counts };
  if (keep !== true) $('#cut').value = String(Math.round(Math.min(230, tone.best + 45)));
  cutAt();
}
function cutAt() {
  const v = Number($('#cut').value);
  const { g, best, counts } = tone;
  const dark = g.d.reduce((s, x) => s + (x <= v ? 1 : 0), 0);
  $('#cutV').textContent = v;
  show($('#cutPic'), threshold(g, v));
  const cv = $('#hist');
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  if (W) {
    const c = sharp(cv, W, H);
    const top = [...counts].sort((a, b) => b - a)[4] || 1;
    const X = (i) => (i / 256) * W;
    counts.forEach((n, i) => {
      c.fillStyle = String(i <= v ? css('--w-ink') : css('--accent'));
      const t = Math.min(1, n / top) * (H - 26);
      c.fillRect(X(i), H - t, W / 256 + 0.4, t);
    });
    c.fillStyle = String(css('--w-ink'));
    c.fillRect(X(v) - 1, 18, 2, H);
    c.font = `600 13px ${getComputedStyle(document.body).fontFamily}`;
    c.textAlign = X(best) > W * 0.7 ? 'right' : 'left';
    c.fillStyle = String(css('--w-dim'));
    c.fillText('best cut', X(best) + (X(best) > W * 0.7 ? -7 : 7), 11);
    c.setLineDash([4, 4]);
    c.strokeStyle = String(css('--w-dim'));
    c.beginPath();
    c.moveTo(X(best), 0);
    c.lineTo(X(best), H);
    c.stroke();
  }
  const off = v - best;
  say(
    '#cutSays',
    `${n0((100 * dark) / g.d.length)}% of the pixels go black. `,
    Math.abs(off) < 1.5
      ? hit('That’s the best cut.')
      : hit(`That’s ${n0(Math.abs(off))} too ${off > 0 ? 'bright' : 'dark'}`),
    Math.abs(off) < 1.5 ? ' It leaves the dark and bright groups as far apart as they’ll go.' : '.',
  );
}
$('#cut').addEventListener('input', cutAt);
$('#auto').addEventListener('click', () => {
  const from = Number($('#cut').value);
  const to = Math.round(tone.best);
  tween((t) => {
    $('#cut').value = String(Math.round(from + (to - from) * t));
    cutAt();
  }, 700);
});

// ── the race ──
const weights = () => {
  const line = gaussian1d(Number($('#sig').value));
  return { line, n: line.length };
};
function drawRace(ms) {
  const { n } = weights();
  $('#sigV').textContent = $('#sig').value;
  const rows = [
    ['One big square', n * n, ms?.[0]],
    ['A row, then a column', 2 * n, ms?.[1]],
  ];
  const most = ms ? Math.max(...ms) : n * n;
  $('#racers').replaceChildren(
    ...rows.map(([t, k, m]) =>
      h(
        'div',
        { class: 'racer' },
        h('b', {}, t),
        h('span', {}, `${n0(k)} multiplications a pixel`),
        h('i', {}, h('em', { style: { width: `${Math.max(0.6, (100 * (m ?? k)) / most)}%` } })),
        h('strong', {}, m === undefined ? '' : `${m < 10 ? m.toFixed(1) : n0(m)} ms`),
      ),
    ),
  );
  if (!ms) say('#raceSays', `At this softness the square is ${n} × ${n}.`);
}
$('#sig').addEventListener('input', () => drawRace());
$('#go').addEventListener('click', async (e) => {
  e.target.disabled = true;
  say('#raceSays', 'Running both on the picture above…');
  await new Promise((r) => setTimeout(r, 60));
  const p = gray(small(state.pic, 320));
  const { line } = weights();
  const time = (f, times) => {
    let best = Infinity;
    let out;
    for (let i = 0; i < times; i++) {
      const t = performance.now();
      out = f();
      best = Math.min(best, performance.now() - t);
    }
    return [best, out];
  };
  const [b, two] = time(() => twoPass(p, line), 4);
  const [a, one] = time(() => correlate(p, outer(line)), 1);
  let far = 0;
  one.d.forEach((v, i) => {
    far = Math.max(far, Math.abs(v - two.d[i]));
  });
  drawRace([a, Math.max(b, 0.1)]);
  if (!still())
    document
      .querySelectorAll('#racers em')
      .forEach((el) => animate(el, { transform: ['scaleX(0)', 'scaleX(1)'] }, { duration: 0.8, ease: 'easeOut' }));
  say(
    '#raceSays',
    hit(`${n0(a / Math.max(b, 0.1))} times faster`),
    ` on your device just now. The two answers differ by at most ${far < 1e-9 ? 'a rounding error' : far.toFixed(6)}.`,
  );
  e.target.disabled = false;
});

// ── go ──
state.recipe = RECIPES['Pencil outline'].map(([id, a]) => fresh(id, a));
recipeName = 'Pencil outline';
drawRecipes();
recipeName = '';
drawSteps();
drawSources();
drawNine();
watch('#grid', () => {
  if (!look.own) {
    look.x = Math.round(state.pic.w * 0.39);
    look.y = Math.round(state.pic.h * 0.735);
  }
  look.own = false;
  weigh();
  scan3d ??= makeScan();
  scan3d.wake();
});
watch('#trace', drawTrace);
watch('#specks', drawSpecks);
watch('#tones', drawTones);
drawRace();
onResize($('#hist'), () => tone && cutAt());
onTheme(() => tone && cutAt());
await take('still');
