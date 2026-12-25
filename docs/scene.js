// The hero's scene: the picture in the darkroom as a field of blocks, one for each pixel of a small copy. Brighter pixels
// stand taller. A line sweeps across and swaps the picture for whatever the current filters make of it, then back.
export default function field(s) {
  const { THREE, live, night, root, tick, label, pick, plain, tilt, A, lite } = s;
  if (!live.pics) return;
  const W = 6.6, group = new THREE.Group(), box = new THREE.BoxGeometry(1, 1, 1), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3(), K = new THREE.Color(), hot = A.clone();
  root.add(group); tilt(0.92);
  let mesh, n = 0, w = 0, h = 0, u = 1, seen = null, from, to;
  const bar = plain(new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.9, 1), new THREE.MeshBasicMaterial({ color: hot, transparent: true, opacity: 0.55 }))); group.add(bar);
  const ends = [new THREE.Object3D(), new THREE.Object3D()], tags = ends.map((o, i) => { group.add(o); return label(i ? 'Filtered' : 'Original', o, { dy: 18 }); });
  const extent = plain(new THREE.Mesh(box, new THREE.MeshBasicMaterial())); extent.visible = false; extent.position.y = 0.35; group.add(extent);   // what the camera frames
  if (night) { const lamp = new THREE.DirectionalLight(0xffffff, 2.2); lamp.position.set(-2, 6, 5); root.add(lamp); }
  function lay() {
    seen = live.pics; ({ w, h } = seen.before); n = w * h; u = W / w;
    if (mesh) { group.remove(mesh); mesh.dispose(); }
    mesh = plain(new THREE.InstancedMesh(box, new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0 }), n)); mesh.frustumCulled = false; mesh.userData.loose = true; group.add(mesh); extent.scale.set(W, 0.7, h * u);
    pick(mesh, (hit) => live.point?.((hit.instanceId % w) / w, Math.floor(hit.instanceId / w) / h));
    bar.scale.z = h * u + 0.3;
  }
  const px = (p, i) => (p.c === 3 ? [p.d[i * 3], p.d[i * 3 + 1], p.d[i * 3 + 2]] : [p.d[i], p.d[i], p.d[i]]), lum = (a) => (0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]) / 255;
  lay();
  let x = -0.2;
  tick.push((t, dt) => {
    if (live.pics !== seen) { if (live.pics.before.w * live.pics.before.h !== n || live.pics.before.w !== w) lay(); else seen = live.pics; }
    // out and back with a rest at each end
    const c = (t % 11) / 11, k = c < 0.4 ? c / 0.4 : c < 0.55 ? 1 : c < 0.95 ? 1 - (c - 0.55) / 0.4 : 0; x = -0.06 + k * 1.12; from = seen.before; to = seen.after;
    for (let i = 0; i < n; i++) {
      const cx = i % w, cy = Math.floor(i / w), at = (cx + 0.5) / w, side = Math.max(0, Math.min(1, (x - at) * 14 + 0.5)), a = px(from, i), b = px(to, i), v = lum(a) * (1 - side) + lum(b) * side, wave = Math.exp(-(((at - x) * 16) ** 2)) * 0.34, tall = 0.05 + v * 0.62 + wave;
      mesh.setMatrixAt(i, M.compose(P.set((cx - (w - 1) / 2) * u, tall / 2, (cy - (h - 1) / 2) * u), Q, S.set(u * 0.93, tall, u * 0.93)));
      K.setRGB((a[0] + (b[0] - a[0]) * side) / 255, (a[1] + (b[1] - a[1]) * side) / 255, (a[2] + (b[2] - a[2]) * side) / 255, THREE.SRGBColorSpace); if (wave > 0.02) K.lerp(hot, Math.min(0.6, wave * 1.6)); mesh.setColorAt(i, K);
    }
    mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
    bar.position.set((x - 0.5) * W, 0.45, 0); bar.visible = x > -0.02 && x < 1.02;
    ends[0].position.set(W * 0.44, 0, (h * u) / 2 + 0.1); ends[1].position.set(-W * 0.44, 0, (h * u) / 2 + 0.1); tags[0].on = x < 0.8; tags[1].on = x > 0.2;
  });
}
