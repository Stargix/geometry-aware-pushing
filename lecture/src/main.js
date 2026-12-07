import * as THREE from 'three';
import geo from '../data/geometry.json';
import novel from '../data/novel.json';
import R from '../data/novel_results.json'; // analyze_novel_tools.py --out
import T200 from '../data/tools200.json';
import D from './data.js';

const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const sections = [...document.querySelectorAll('section.sec')];
const rail = document.querySelector('.rail');
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const C = { mp: '#3fd0e0', px: '#3987e5', me: '#eb6834', blind: '#7f8fa3', geo: '#eda100', rma: '#1fbf85', grey: '#7f8fa3', ink: '#e6edf3', muted: '#8d9cb0', line: '#243241' };
const fmt = (v, d = 1) => (v > 0 ? '' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);

/* ---------- rail + current section ---------- */
const railLinks = new Map();
for (const s of sections) {
  const a = Object.assign(document.createElement('a'), { href: '#' + s.id, textContent: s.dataset.rail || s.id });
  rail.append(a); railLinks.set(s, a);
}
let current = null;
function activate(sec) {
  if (sec === current) return;
  current?.classList.remove('is-active');
  current = sec; sec.classList.add('is-active');
  history.replaceState(null, '', '#' + sec.id);
  railLinks.forEach((a, s) => a.setAttribute('aria-current', s === sec));
  mount3d(sec);
  playVideos(sec);
}

/* ---------- tabs ---------- */
const tabsOf = sec => [...sec.querySelectorAll('[role=tab]')];
function selectTab(sec, i) {
  const tabs = tabsOf(sec); if (!tabs[i]) return;
  tabs.forEach((t, j) => t.setAttribute('aria-selected', j === i));
  sec.querySelectorAll('[role=tabpanel]').forEach((p, j) => (p.hidden = j !== i));
  sec.dispatchEvent(new CustomEvent('tabchange', { detail: i }));
}
document.addEventListener('click', e => {
  const t = e.target.closest('[role=tab]'); if (!t) return;
  const sec = t.closest('section'); selectTab(sec, tabsOf(sec).indexOf(t));
});
function stepTab(d) {
  const tabs = tabsOf(current); if (!tabs.length) return;
  const i = tabs.findIndex(t => t.getAttribute('aria-selected') === 'true');
  selectTab(current, (i + d + tabs.length) % tabs.length);
}

/* ---------- keyboard ---------- */
function go(d) {
  const i = sections.indexOf(current);
  sections[Math.max(0, Math.min(sections.length - 1, i + d))].scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' });
}
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest('input,textarea,select,video,[contenteditable]')) return;
  const k = e.key, map = { ArrowDown: () => go(1), PageDown: () => go(1), ArrowUp: () => go(-1), PageUp: () => go(-1),
    ArrowRight: () => stepTab(1), ArrowLeft: () => stepTab(-1), ' ': () => go(e.shiftKey ? -1 : 1) };
  if (map[k]) { e.preventDefault(); map[k](); }
  else if (/^[1-9]$/.test(k)) selectTab(current, +k - 1);
});

/* ---------- small helpers ---------- */
function svg(w, h, label) {
  const s = document.createElementNS(NS, 'svg');
  s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.setAttribute('role', 'img');
  if (label) s.setAttribute('aria-label', label);
  return s;
}
function add(parent, tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e); return e;
}
/** Horizontal bars. rows: [{label, value, color, text}]. Updates in place when the labels match (bars animate). */
function bars(el, rows, { domain = [0, 100], unit = '%', w = 760, rowH = 38, labelW = 230, dec = 1 } = {}) {
  const sig = rows.map(r => r.label).join('|') + domain.join(',');
  const [lo, hi] = domain, x0 = labelW + 10, span = w - x0 - 70;
  const X = v => x0 + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * span;
  const zero = X(Math.max(lo, Math.min(hi, 0)));
  if (el._sig !== sig) {
    el.replaceChildren();
    const s = svg(w, rows.length * rowH + 10, rows.map(r => `${r.label}: ${r.text ?? r.value}`).join('; '));
    if (lo < 0) add(s, 'line', { x1: zero, x2: zero, y1: 0, y2: rows.length * rowH + 4, stroke: C.line, 'stroke-width': 2 });
    el._items = rows.map((r, i) => {
      const y = i * rowH + 6;
      add(s, 'text', { x: labelW, y: y + rowH / 2 + 2, 'text-anchor': 'end', 'font-size': 15, fill: C.ink }, r.label);
      add(s, 'rect', { x: x0, y, width: span, height: rowH - 12, fill: '#16212d', rx: 3 });
      const bar = add(s, 'rect', { class: 'bar', x: zero, y, width: 0, height: rowH - 12, rx: 3 });
      const t = add(s, 'text', { class: 'm', y: y + rowH / 2 + 2, 'font-size': 14 });
      return { bar, t };
    });
    el.append(s); el._sig = sig;
  }
  rows.forEach((r, i) => {
    const { bar, t } = el._items[i], xv = X(r.value);
    bar.setAttribute('x', Math.min(zero, xv)); bar.setAttribute('width', Math.max(1, Math.abs(xv - zero)));
    bar.setAttribute('fill', r.color);
    t.textContent = r.text ?? (fmt(r.value, dec) + (unit ? ' ' + unit : ''));
    const right = r.value > 0 || lo >= 0;
    t.setAttribute('x', right ? Math.max(xv, zero) + 8 : Math.min(xv, zero) - 8);
    t.setAttribute('text-anchor', right ? 'start' : 'end');
    t.setAttribute('fill', r.dim ? C.muted : C.ink);
  });
}
/** A row of pressable buttons; returns a setter. */
function buttons(host, items, onPick, { initial = 0, cls = '' } = {}) {
  const bs = items.map((it, i) => {
    const b = Object.assign(document.createElement('button'), { className: 'btn ' + cls, textContent: it.label ?? it });
    b.setAttribute('aria-pressed', i === initial); b.addEventListener('click', () => pick(i)); host.append(b); return b;
  });
  function pick(i) { bs.forEach((b, j) => b.setAttribute('aria-pressed', i === j)); onPick(i, items[i]); }
  pick(initial); return pick;
}
function pressGroup(host, onPick) {
  const bs = $$('.btn', host);
  bs.forEach(b => b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', x === b)); onPick(b.dataset); }));
  const on = bs.find(b => b.getAttribute('aria-pressed') === 'true') || bs[0]; onPick(on.dataset);
}

/* ================= 3D ================= */
let renderer = null;
try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); }
catch { /* no WebGL: stages stay empty */ }
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100); camera.position.set(0, 0, 9);
const labelLayer = Object.assign(document.createElement('div'), { className: 'labels' });
const built = new Map();
let active = null, host = null;

const dot = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d'); g.beginPath(); g.arc(32, 32, 28, 0, Math.PI * 2); g.fillStyle = '#fff'; g.fill();
  return new THREE.CanvasTexture(c);
})();
function pointsObj(THREE, positions, colors, size) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  return new THREE.Points(g, new THREE.PointsMaterial({ size, map: dot, alphaTest: 0.4, vertexColors: true, transparent: true }));
}
/** Tool cloud in scene units: tool axis (+z in the mount frame) points down, centred, about 4.4 units tall. */
function toolUnits(seed) {
  const c = geo.clouds[seed], p = c.xyz;
  const mean = [0, 1, 2].map(k => p.reduce((s, q) => s + q[k], 0) / p.length);
  const ext = Math.max(...[0, 1, 2].map(k => Math.max(...p.map(q => q[k])) - Math.min(...p.map(q => q[k]))));
  const s = 4.4 / ext;
  return { c, pts: p.map(q => [(q[0] - mean[0]) * s, -(q[2] - mean[2]) * s, (q[1] - mean[1]) * s]), origin: [-mean[0] * s, mean[2] * s, -mean[1] * s] };
}
const col = h => new THREE.Color(h);

function makeScene(builder, sec) {
  const scene = new THREE.Scene(), group = new THREE.Group(); scene.add(group);
  scene.add(new THREE.AmbientLight(0xffffff, 1.1));
  const labels = [];
  const label = (text, obj, cls = '') => {
    const el = Object.assign(document.createElement('span'), { className: 'lbl ' + cls, textContent: text });
    labels.push({ el, obj }); return el;
  };
  const update = builder({ THREE, group, label, sec }) || (() => {});
  return { scene, group, labels, update, rot: { x: -0.15, y: 0.5 }, home: { x: -0.15, y: 0.5 }, vel: { x: 0, y: 0 } };
}
function mount3d(sec) {
  const stage = sec.querySelector('.stage'), builder = SCENES[sec.dataset.scene];
  if (!renderer || !stage || !builder) { active = null; return; }
  if (!built.has(sec.id)) built.set(sec.id, makeScene(builder, sec));
  active = built.get(sec.id); host = stage;
  stage.append(renderer.domElement, labelLayer);
  labelLayer.replaceChildren(...active.labels.map(l => l.el));
  resize();
}
function resize() {
  if (!host || !renderer) return;
  const { width: w, height: h } = host.getBoundingClientRect();
  renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix();
}
if (renderer) {
  new ResizeObserver(resize).observe(document.body);
  const c = renderer.domElement; let drag = null;
  c.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); });
  c.addEventListener('pointermove', e => {
    if (!drag || !active) return;
    active.vel.y = (e.clientX - drag.x) * 0.006; active.vel.x = (e.clientY - drag.y) * 0.006;
    active.rot.y += active.vel.y; active.rot.x = Math.max(-1.3, Math.min(1.3, active.rot.x + active.vel.x));
    drag = { x: e.clientX, y: e.clientY };
  });
  c.addEventListener('pointerup', () => (drag = null));
  c.addEventListener('dblclick', () => { if (active) { Object.assign(active.rot, active.home); active.vel.x = active.vel.y = 0; } });
  const v = new THREE.Vector3();
  renderer.setAnimationLoop(t => {
    if (!active || document.hidden) return;
    if (!drag) {
      active.rot.y += active.vel.y + (reduce ? 0 : 0.0015);
      active.rot.x = Math.max(-1.3, Math.min(1.3, active.rot.x + active.vel.x));
      active.vel.x *= 0.93; active.vel.y *= 0.93;
    }
    active.group.rotation.set(active.rot.x, active.rot.y, 0);
    active.update(t / 1000);
    renderer.render(active.scene, camera);
    const w = c.clientWidth, h = c.clientHeight;
    for (const { el, obj } of active.labels) {
      obj.getWorldPosition(v).project(camera);
      el.style.transform = `translate(${((v.x + 1) / 2) * w}px,${((1 - v.y) / 2) * h}px) translate(-50%,-160%)`;
      el.style.opacity = v.z < 1 && obj.visible !== false ? 1 : 0;
    }
  });
}
function anchor(THREE, group, p) { const o = new THREE.Object3D(); o.position.set(...p); group.add(o); return o; }
const centroid = (pts, keep) => {
  const sel = pts.filter((_, i) => keep(i)); if (!sel.length) return [0, 0, 0];
  return [0, 1, 2].map(k => sel.reduce((s, q) => s + q[k], 0) / sel.length);
};

const SCENES = {
  toolcloud({ THREE, group, label, sec }) {
    const { c, pts, origin } = toolUnits(sec.dataset.tool);
    const colors = pts.flatMap((_, i) => col(c.head[i] ? C.me : C.mp).toArray());
    group.add(pointsObj(THREE, pts.flat(), colors, 0.075));
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.12, 32), new THREE.MeshStandardMaterial({ color: 0x7f8fa3 }));
    m.position.set(...origin); group.add(m);
    label('flange / mount', m, 'dim');
    label('head', anchor(THREE, group, centroid(pts, i => c.head[i])), 'warm');
    label('support', anchor(THREE, group, centroid(pts, i => !c.head[i])), 'acc');
  },
  resample({ THREE, group, label, sec }) {
    const { c, pts } = toolUnits(sec.dataset.tool);
    group.add(pointsObj(THREE, pts.flat(), pts.flatMap(() => col('#46607a').toArray()), 0.07));
    const pick = pointsObj(THREE, new Array(64 * 3).fill(0), new Array(64 * 3).fill(1), 0.2);
    group.add(pick);
    const pos = pick.geometry.attributes.position, colr = pick.geometry.attributes.color;
    let seed = 1;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    function draw() {
      const idx = [...pts.keys()].sort(() => rnd() - 0.5).slice(0, 64);
      idx.forEach((k, j) => { pos.setXYZ(j, ...pts[k]); colr.setXYZ(j, ...col(c.head[k] ? C.me : C.mp).toArray()); });
      pos.needsUpdate = colr.needsUpdate = true;
    }
    draw();
    sec.addEventListener('redraw', draw);
    label('64 drawn points', anchor(THREE, group, centroid(pts, () => true)), 'acc');
  },
  regions({ THREE, group, label, sec }) {
    const { c, pts } = toolUnits(sec.dataset.tool);
    const p = pointsObj(THREE, pts.flat(), new Array(pts.length * 3).fill(1), 0.085); group.add(p);
    const colr = p.geometry.attributes.color;
    const base = i => (c.head[i] ? C.me : C.mp);
    const keep = { all: () => true, head: i => c.head[i], support: i => !c.head[i], tip: i => c.tip[i], notip: i => !c.tip[i] };
    function show(r) {
      pts.forEach((_, i) => colr.setXYZ(i, ...col(keep[r](i) ? (c.tip[i] && r === 'tip' ? C.ink : base(i)) : '#1c2733').toArray()));
      colr.needsUpdate = true;
    }
    show('all');
    sec.addEventListener('region', e => show(e.detail));
    sec.addEventListener('tabchange', e => { if (e.detail !== 1) show('all'); });
    label('head', anchor(THREE, group, centroid(pts, i => c.head[i])), 'warm');
    label('tip (last 2 cm)', anchor(THREE, group, centroid(pts, i => c.tip[i])), '');
    if (c.head.some(h => !h)) label('support', anchor(THREE, group, centroid(pts, i => !c.head[i])), 'acc');
  },
  coverage({ THREE, group, label, sec }) {
    const T = geo.tools, keys = ['length', 'lever', 'tip'];
    const lo = keys.map(k => Math.min(...T.map(t => t[k]))), hi = keys.map(k => Math.max(...T.map(t => t[k])));
    const P = t => keys.map((k, j) => ((t[k] - lo[j]) / (hi[j] - lo[j]) - 0.5) * 4.4);
    const GC = { training: '#3fd0e0', bank64: '#3987e5', bank256: '#5b6b80', stretch: '#eb6834', test: '#e6edf3' };
    const objs = {};
    for (const g of Object.keys(GC)) {
      const ts = T.filter(t => t.group === g);
      objs[g] = pointsObj(THREE, ts.flatMap(P), ts.flatMap(() => col(GC[g]).toArray()), g === 'training' ? 0.24 : g === 'bank256' ? 0.12 : 0.17);
      group.add(objs[g]);
    }
    const ax = new THREE.LineBasicMaterial({ color: 0x3a4b5e });
    const o = [-2.2, -2.2, -2.2];
    [[2.2, -2.2, -2.2], [-2.2, 2.2, -2.2], [-2.2, -2.2, 2.2]].forEach(e =>
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...o), new THREE.Vector3(...e)]), ax)));
    label(`length ${lo[0].toFixed(0)}→${hi[0].toFixed(0)} cm`, anchor(THREE, group, [2.2, -2.2, -2.2]), 'dim');
    label(`lever arm →${hi[1].toFixed(0)} cm`, anchor(THREE, group, [-2.2, 2.2, -2.2]), 'dim');
    label(`tip offset →${hi[2].toFixed(0)} cm`, anchor(THREE, group, [-2.2, -2.2, 2.2]), 'dim');
    sec.addEventListener('groups', e => Object.entries(objs).forEach(([g, ob]) => (ob.visible = e.detail.has(g))));
  },
  novel({ THREE, group, label, sec }) {
    const n = novel[0].xyz.length / 3, p = pointsObj(THREE, new Array(n * 3).fill(0), new Array(n * 3).fill(1), 0.12); group.add(p);
    p.frustumCulled = false;
    const pos = p.geometry.attributes.position, colr = p.geometry.attributes.color;
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.12, 32), new THREE.MeshStandardMaterial({ color: 0x7f8fa3 })); group.add(m);
    label('mount', m, 'dim');
    const show = i => {
      const x = novel[i].xyz, lo = [0, 0, 0], hi = [0, 0, 0]; // starts at the mount, so it stays in the picture
      x.forEach((v, j) => { lo[j % 3] = Math.min(lo[j % 3], v); hi[j % 3] = Math.max(hi[j % 3], v); });
      const s = 4.4 / Math.max(...hi.map((h, k) => h - lo[k])), c = hi.map((h, k) => (h + lo[k]) / 2);
      for (let j = 0; j < n; j++) {
        pos.setXYZ(j, (x[3 * j] - c[0]) * s, -(x[3 * j + 2] - c[2]) * s, (x[3 * j + 1] - c[1]) * s);
        colr.setXYZ(j, ...col(C.mp).toArray());
      }
      pos.needsUpdate = colr.needsUpdate = true; m.position.set(-c[0] * s, c[2] * s, -c[1] * s);
    };
    show(Math.max(0, $$('#nov-grid button').findIndex(b => b.getAttribute('aria-pressed') === 'true')));
    sec.addEventListener('tool', e => show(e.detail));
  },
};

/* ================= 2D figures for theory sections ================= */
function figPath() {
  const s = svg(560, 380, 'A curved path with four checkpoints and the 2.5 cm band around it; illustrative');
  const d = 'M 60 300 C 180 300 220 120 360 120 S 500 220 520 80';
  add(s, 'path', { d, fill: 'none', stroke: '#16313a', 'stroke-width': 46, 'stroke-linecap': 'round' });
  add(s, 'path', { d, fill: 'none', stroke: C.mp, 'stroke-width': 3, 'stroke-dasharray': '8 6' });
  [[175, 248], [300, 128], [430, 160], [520, 80]].forEach(([x, y], i) => {
    add(s, 'circle', { cx: x, cy: y, r: 8, fill: 'none', stroke: C.ink, 'stroke-width': 2 });
    add(s, 'text', { x: x + 12, y: y - 12, 'font-size': 13, class: 'm', fill: C.muted }, `checkpoint ${i + 1}`);
  });
  add(s, 'circle', { cx: 60, cy: 300, r: 16, fill: C.me });
  add(s, 'text', { x: 60, y: 340, 'text-anchor': 'middle', 'font-size': 14 }, 'disk');
  add(s, 'text', { x: 300, y: 200, 'font-size': 14, fill: C.muted }, 'band: ±2.5 cm around the path');
  add(s, 'text', { x: 20, y: 30, 'font-size': 13, class: 'm', fill: '#eda100' }, 'illustrative path');
  $('#fig-path').append(s);
}
function boxes(s, items, y, h) {
  items.forEach(([x, w, t, c, sub]) => {
    add(s, 'rect', { x, y, width: w, height: h, rx: 10, fill: '#111a24', stroke: c, 'stroke-width': 2 });
    add(s, 'text', { x: x + w / 2, y: y + h / 2 + (sub ? -2 : 5), 'text-anchor': 'middle', 'font-size': 15 }, t);
    if (sub) add(s, 'text', { x: x + w / 2, y: y + h / 2 + 18, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, sub);
  });
}
function arrow(s, x1, y1, x2, y2, c = C.muted) {
  add(s, 'line', { x1, y1, x2, y2, stroke: c, 'stroke-width': 2 });
  const a = Math.atan2(y2 - y1, x2 - x1), L = 9;
  add(s, 'path', { d: `M${x2} ${y2} L${x2 - L * Math.cos(a - 0.4)} ${y2 - L * Math.sin(a - 0.4)} L${x2 - L * Math.cos(a + 0.4)} ${y2 - L * Math.sin(a + 0.4)} Z`, fill: c });
}
function figThree() {
  const s = svg(560, 400, 'What each policy sees: blind sees the state, memory the state and its history, geometry the state and 64 surface points');
  [['blind', C.blind, 'arm + disk + path', 'MLP'], ['memory', C.me, 'state + its own history', 'LSTM (256) → MLP'], ['geometry', C.geo, 'state + 64 surface points', 'MLP']].forEach(([n, c, inp, net], i) => {
    const y = 30 + i * 125;
    boxes(s, [[10, 200, inp, C.line], [260, 170, net, c], [470, 80, 'action', C.line]], y, 70);
    arrow(s, 210, y + 35, 258, y + 35); arrow(s, 430, y + 35, 468, y + 35);
    add(s, 'text', { x: 260, y: y - 6, 'font-size': 14, fill: c, class: 'm' }, n);
    if (n === 'memory') add(s, 'path', { d: `M 330 ${y + 70} q 15 28 30 0`, fill: 'none', stroke: c, 'stroke-width': 2 });
  });
  $('#fig-three').append(s);
}
function figPointNet() {
  const s = svg(560, 400, 'PointNet: a shared network per point, max over points, a shape code. RMA: a teacher sees the shape, a student estimates its code from history');
  add(s, 'text', { x: 10, y: 22, 'font-size': 14, class: 'm', fill: C.px }, 'PointNet');
  for (let i = 0; i < 4; i++) { add(s, 'circle', { cx: 30, cy: 55 + i * 30, r: 7, fill: C.px }); arrow(s, 40, 55 + i * 30, 90, 55 + i * 30); }
  boxes(s, [[92, 120, 'shared MLP', C.px, 'same weights'], [260, 80, 'max', C.px], [380, 170, '64-number code', C.px]], 60, 70);
  arrow(s, 212, 95, 258, 95); arrow(s, 340, 95, 378, 95);
  add(s, 'text', { x: 10, y: 222, 'font-size': 14, class: 'm', fill: C.rma }, 'RMA');
  boxes(s, [[10, 160, 'teacher: sees shape', C.line, 'phase 1, PPO'], [200, 150, 'code z', C.px], [380, 170, 'action MLP', C.line, 'frozen in phase 2']], 236, 62);
  boxes(s, [[10, 160, 'student: history', C.rma, 'phase 2, regression'], [200, 150, 'estimate ẑ ≈ z', C.rma]], 320, 62);
  arrow(s, 170, 267, 198, 267); arrow(s, 350, 267, 378, 267); arrow(s, 170, 351, 198, 351); arrow(s, 350, 351, 420, 300, C.rma);
  $('#fig-pointnet').append(s);
}
function figBoth() {
  const s = svg(560, 300, 'Memory plus PointNet: points to PointNet to a shape code, joined with the state, into an LSTM, then an MLP to the action');
  boxes(s, [[10, 120, '64 points', C.line, 'resampled'], [170, 120, 'PointNet', C.px, '64-number code']], 30, 60);
  boxes(s, [[10, 120, 'arm, disk, path', C.line]], 170, 60);
  boxes(s, [[330, 100, 'LSTM 256', C.mp, 'memory'], [460, 90, 'MLP → act', C.line]], 100, 60);
  arrow(s, 130, 60, 168, 60); arrow(s, 290, 60, 328, 120); arrow(s, 130, 200, 328, 140); arrow(s, 430, 130, 458, 130);
  add(s, 'path', { d: 'M 360 160 q 20 40 40 0', fill: 'none', stroke: C.mp, 'stroke-width': 2 });
  add(s, 'text', { x: 280, y: 270, 'font-size': 13, fill: C.muted, 'text-anchor': 'middle' }, 'all three parts are trained together by PPO');
  $('#fig-both').append(s);
}
function figConfirm() {
  const s = svg(560, 360, 'Thirty-two confirmation tools in three sets, and five probes');
  boxes(s, [[10, 170, '16 held-out', C.line, 'tools 400–415'], [195, 170, '4 hammers + 4 hooks', C.line, 'tools 500–507'], [380, 170, '8 forks', C.me, 'a new family, 600–607']], 30, 70);
  add(s, 'text', { x: 10, y: 150, 'font-size': 14, class: 'm', fill: C.muted }, 'probes: change one input at test time');
  ['wrong shape', 'memory cleared', '5 mm noise', '5° mount error', 'one side only'].forEach((t, i) =>
    boxes(s, [[10 + (i % 3) * 185, 170, t, i < 2 ? C.me : C.line]], 165 + Math.floor(i / 3) * 80, 56));
  $('#fig-confirm').append(s);
}
function figTree() {
  const s = svg(560, 380, 'Regression tree for memory on 200 tools: parts up to 4 and lever arm up to 3.2 cm 91.7 percent; parts up to 4, lever arm over 3.2 cm 87.6; more than 4 parts with tip offset up to 8.2 cm 60.6; more than 4 parts with tip offset over 8.2 cm 40.0');
  const node = (x, y, t, c = C.line) => boxes(s, [[x - 80, 160, t, c]], y, 48);
  node(280, 20, 'built from ≤ 4 parts ?');
  node(140, 120, 'lever arm ≤ 3.2 cm ?'); node(420, 120, 'tip offset ≤ 8.2 cm ?');
  arrow(s, 240, 68, 160, 118); arrow(s, 320, 68, 400, 118);
  add(s, 'text', { x: 180, y: 96, 'font-size': 12, class: 'm', fill: C.muted }, 'yes'); add(s, 'text', { x: 370, y: 96, 'font-size': 12, class: 'm', fill: C.muted }, 'no');
  const leaf = (x, v, n) => {
    add(s, 'rect', { x: x - 60, y: 240, width: 120, height: 100, rx: 10, fill: '#111a24', stroke: v < 50 ? C.me : C.line, 'stroke-width': 2 });
    add(s, 'text', { x, y: 290, 'text-anchor': 'middle', 'font-size': 26, 'font-weight': 800, fill: v < 50 ? C.me : C.mp }, v.toFixed(0) + ' %');
    add(s, 'text', { x, y: 318, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, `${n} tools`);
  };
  leaf(70, 91.7, 26); leaf(210, 87.6, 38); leaf(350, 60.6, 93); leaf(490, 40.0, 43);
  arrow(s, 110, 168, 75, 238); arrow(s, 170, 168, 205, 238); arrow(s, 390, 168, 355, 238); arrow(s, 450, 168, 485, 238);
  add(s, 'text', { x: 280, y: 370, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'memory’s success, mean of the tools in each leaf (256-tool policy, 3 seeds)');
  $('#fig-tree').append(s);
}

/* ================= demos ================= */
function demoRule() {
  let shape = 'curve', err = 1.5;
  const chart = $('#rule-chart');
  function draw() {
    chart.replaceChildren();
    const s = svg(760, 260, `A push with ${err} cm largest sideways error on a ${shape} path`);
    const px = 14; // px per cm
    const path = t => shape === 'straight' ? [60 + t * 640, 140] : [60 + t * 640, 140 - 70 * Math.sin(t * Math.PI * 1.2)];
    const norm = t => { const t0 = Math.min(t, 0.99), a = path(t0), b = path(t0 + 0.01); const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy); return [-dy / L, dx / L]; };
    let band = '', mid = '', trace = '';
    for (let i = 0; i <= 100; i++) { const t = i / 100, [x, y] = path(t); mid += `${i ? 'L' : 'M'}${x} ${y}`; }
    add(s, 'path', { d: mid, fill: 'none', stroke: '#16313a', 'stroke-width': 2 * 2.5 * px, 'stroke-linecap': 'round' });
    add(s, 'path', { d: mid, fill: 'none', stroke: C.mp, 'stroke-width': 2, 'stroke-dasharray': '7 6' });
    for (let i = 0; i <= 100; i++) {
      const t = i / 100, [x, y] = path(t), [nx, ny] = norm(t), off = err * px * Math.sin(t * Math.PI) * (0.6 + 0.4 * Math.sin(t * 9));
      trace += `${i ? 'L' : 'M'}${x + nx * off} ${y + ny * off}`;
    }
    const ok = err <= 2.5;
    add(s, 'path', { d: trace, fill: 'none', stroke: ok ? C.ink : C.me, 'stroke-width': 3 });
    [0.25, 0.5, 0.75, 1].forEach(t => { const [x, y] = path(t); add(s, 'circle', { cx: x, cy: y, r: 6, fill: 'none', stroke: C.ink, 'stroke-width': 2 }); });
    add(s, 'text', { x: 60, y: 245, 'font-size': 13, class: 'm', fill: C.muted }, 'shaded band = ±2.5 cm · dots = checkpoints · white = the disk’s path');
    chart.append(s);
    $('#rule-take').textContent = ok ? `Largest sideways error ${err.toFixed(1)} cm ≤ 2.5 cm: this push counts as a success (if it also stops still for 0.3 s).`
      : `Largest sideways error ${err.toFixed(1)} cm > 2.5 cm: a failure, even though the disk reaches the end.`;
    $('#rule-take').className = 'take' + (ok ? '' : ' warm');
    $('#xt-v').textContent = err.toFixed(1) + ' cm';
  }
  $('#xt').addEventListener('input', e => { err = +e.target.value; draw(); });
  pressGroup($('#rule-chart').previousElementSibling.lastElementChild, d => { shape = d.path; draw(); });
  draw();
  // tools spread: real descriptors of the 16 training tools and the held-out/unseen test tools
  const s = svg(760, 320, 'Length against lever arm of the 16 training tools and the 48 test tools');
  const X = v => 70 + v * 18, Y = v => 280 - v * 11;
  add(s, 'line', { x1: 70, x2: 740, y1: 280, y2: 280, stroke: C.line }); add(s, 'line', { x1: 70, x2: 70, y1: 20, y2: 280, stroke: C.line });
  [0, 10, 20, 30].forEach(v => add(s, 'text', { x: X(v), y: 300, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, v + ' cm'));
  [0, 10, 20].forEach(v => add(s, 'text', { x: 62, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v));
  add(s, 'text', { x: 400, y: 316, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'length');
  add(s, 'text', { x: 20, y: 150, 'font-size': 12, class: 'm', fill: C.muted, transform: 'rotate(-90 20 150)', 'text-anchor': 'middle' }, 'lever arm (cm)');
  for (const t of geo.tools.filter(t => t.group === 'test' || t.group === 'training'))
    add(s, 'circle', { cx: X(t.length), cy: Y(t.lever), r: t.group === 'training' ? 6 : 4, fill: t.group === 'training' ? C.mp : '#5b6b80' });
  add(s, 'circle', { cx: 560, cy: 30, r: 6, fill: C.mp }); add(s, 'text', { x: 572, y: 35, 'font-size': 13 }, '16 training tools');
  add(s, 'circle', { cx: 560, cy: 52, r: 4, fill: '#5b6b80' }); add(s, 'text', { x: 572, y: 57, 'font-size': 13 }, '48 test tools');
  $('#tools-spread').append(s);
}
const SETS3 = ['training tools', 'held-out', 'unseen families'];
function demoThree() {
  pressGroup($('#three-sets'), d => bars($('#three-chart'), [
    { label: 'blind', value: D.v2.blind[d.set], color: C.blind },
    { label: 'memory', value: D.v2.memory[d.set], color: C.me },
    { label: 'geometry', value: D.v2.geometry[d.set], color: C.geo }]));
  buttons($('#three-tools'), D.v2tools.map(t => t.label), i => {
    const t = D.v2tools[i];
    bars($('#tool-chart'), [{ label: 'blind', value: t.v[0], color: C.blind, dec: 0 }, { label: 'memory', value: t.v[1], color: C.me }, { label: 'geometry', value: t.v[2], color: C.geo }], { dec: 0 });
    $('#tool-take').textContent = t.note;
  });
  const gap = () => {
    const on = $('#gap-switch').checked;
    bars($('#gap-chart'), ['memory', 'geometry'].flatMap(p => (on ? [0, 2] : [0]).map(k => ({
      label: `${p} · ${SETS3[k]}`, value: D.v2[p][k], color: p === 'memory' ? C.me : C.geo }))), { labelW: 260 });
  };
  $('#gap-switch').addEventListener('change', gap); gap();
}
function demoPointNet() {
  let P = [[0.2, 0.9, 0.1], [0.7, 0.3, 0.5], [0.1, 0.2, 0.8], [0.9, 0.6, 0.3], [0.4, 0.1, 0.4]];
  const names = ['A', 'B', 'C', 'D', 'E'];
  const feat = p => [p[0], p[1], 0.5 * (p[0] + p[2])];
  function draw(note) {
    const F = P.map(feat), mx = [0, 1, 2].map(j => Math.max(...F.map(f => f[j])));
    const el = $('#pn-chart'); el.replaceChildren();
    const s = svg(760, 250, 'Per-point features and their maximum');
    ['feature 1', 'feature 2', 'feature 3'].forEach((n, j) => add(s, 'text', { x: 170 + j * 150, y: 22, 'text-anchor': 'middle', 'font-size': 13, class: 'm', fill: C.muted }, n));
    P.forEach((p, i) => {
      add(s, 'text', { x: 30, y: 52 + i * 32, 'font-size': 14 }, `point ${names[i]}`);
      F[i].forEach((v, j) => {
        const win = Math.abs(v - mx[j]) < 1e-9;
        add(s, 'rect', { x: 110 + j * 150, y: 36 + i * 32, width: 120 * v, height: 22, rx: 3, fill: win ? C.px : '#2a3a4c' });
        add(s, 'text', { x: 116 + j * 150 + 120 * v, y: 52 + i * 32, 'font-size': 12, class: 'm', fill: win ? C.ink : C.muted }, v.toFixed(2));
      });
    });
    add(s, 'text', { x: 30, y: 228, 'font-size': 14, fill: C.px }, 'max → code');
    mx.forEach((v, j) => { add(s, 'rect', { x: 110 + j * 150, y: 212, width: 120 * v, height: 22, rx: 3, fill: C.mp }); add(s, 'text', { x: 116 + j * 150 + 120 * v, y: 228, 'font-size': 12, class: 'm' }, v.toFixed(2)); });
    el.append(s);
    if (note) $('#pn-take').textContent = note;
  }
  $('#pn-shuffle').addEventListener('click', () => {
    const order = [...P.keys()].sort(() => Math.random() - 0.5);
    P = order.map(i => P[i]); order.forEach((o, k) => (names[k] = 'ABCDE'[o]));
    draw('Shuffled: the rows moved, the max-pooled code did not. PointNet cannot tell point lists apart by their order.');
  });
  $('#pn-move').addEventListener('click', () => {
    const i = Math.floor(Math.random() * 5); P[i] = [Math.random(), Math.random(), Math.random()];
    draw(`Point ${names[i]} moved: the code changes only where it wins (blue) a feature, or starts winning one.`);
  });
  draw();
  pressGroup($('#pn-sets'), d => bars($('#pn-res'), [
    { label: 'geometry MLP', value: D.v2.geometry[d.set], color: C.geo },
    { label: 'PointNet (128 + normals)', value: D.v3.pointnet[d.set], color: C.px },
    { label: 'memory', value: D.v2.memory[d.set], color: C.me },
    { label: 'RMA, LSTM student', value: D.v3.rma[d.set], color: C.rma },
    { label: 'RMA, TCN student', value: D.v3.rma_tcn[d.set], color: C.rma }], { labelW: 250 }));
}
function demoAblate() {
  const steps = ['resample points each episode', 'PointNet encoder instead of MLP', 'add surface normals', '128 points instead of 64'];
  const host = $('#abl-switches'); const st = [false, false, false, false];
  steps.forEach((t, i) => {
    const l = document.createElement('label'); l.className = 'switch';
    l.innerHTML = `<input type="checkbox"> ${t}`; host.append(l);
    const inp = l.firstChild; inp.addEventListener('change', () => { st[i] = inp.checked; draw(); });
  });
  function draw() {
    const k = st.lastIndexOf(true) + 1, chain = st.slice(0, k).every(Boolean);
    const take = $('#abl-take');
    if (!chain) {
      bars($('#abl-chart'), [{ label: 'held-out', value: 0, color: C.grey, text: 'not trained' }, { label: 'unseen families', value: 0, color: C.grey, text: 'not trained' }]);
      take.textContent = 'This combination is outside the chain, so it was never trained. Switch them on in order, top to bottom.'; take.className = 'take warm'; return;
    }
    const a = D.ablation[k];
    bars($('#abl-chart'), [{ label: 'held-out', value: a.v[1], color: C.px }, { label: 'unseen families', value: a.v[2], color: C.px }, { label: 'training tools', value: a.v[0], color: '#2c5b8f' }]);
    take.textContent = `${a.name}: ${a.note}`; take.className = 'take';
  }
  draw();
  pressGroup($('#abl-set'), d => bars($('#abl-eff'), D.ablationEffects.map(e => ({
    label: e.label, value: e[d.set][0], color: e[d.set][1] > 0 || e[d.set][2] < 0 ? (e[d.set][0] > 0 ? C.mp : C.me) : C.grey,
    text: `${fmt(e[d.set][0])} [${fmt(e[d.set][1])}, ${fmt(e[d.set][2])}]` }))
  , { domain: [-20, 20], unit: '', labelW: 280 }));
}
function demoBoth() {
  pressGroup($('#both-sets'), d => bars($('#both-chart'), [
    { label: 'memory + PointNet', value: D.v4p.mp[d.set], color: C.mp },
    { label: 'PointNet64 xyz', value: D.v4p.px[d.set], color: C.px },
    { label: 'memory', value: D.v2.memory[d.set], color: C.me }]));
  buttons($('#both-tools'), D.bothTools.map(t => t.label), i => {
    const t = D.bothTools[i];
    bars($('#both-tool-chart'), [{ label: 'memory + PointNet', value: t.v[0], color: C.mp }, { label: 'memory', value: t.v[1], color: C.me }, { label: 'PointNet64 xyz', value: t.v[2], color: C.px }], { dec: 0 });
    $('#both-tool-take').textContent = t.note;
  });
  bars($('#rma-chart'), [
    { label: 'memory (end to end)', value: 54.3, color: C.me },
    { label: 'RMA LSTM, better teacher', value: 44.7, color: C.rma },
    { label: 'RMA TCN, better teacher', value: 44.7, color: C.rma },
    { label: 'the teacher: PointNet64 xyz', value: 51.8, color: C.px }], { labelW: 270 });
}
function board() {
  const cols = ['policy', 'training', 'held-out', 'unseen'];
  let sortK = 2;
  const tb = $('#board');
  function draw() {
    const rows = [...D.board].sort((a, b) => sortK === 0 ? a[0].localeCompare(b[0]) : b[sortK] - a[sortK]);
    tb.innerHTML = '<tr>' + cols.map((c, i) => `<th ${i === sortK ? 'aria-sort="descending"' : ''} data-k="${i}">${c}${i === sortK ? ' ↓' : ''}</th>`).join('') + '</tr>' +
      rows.map(r => `<tr class="${r[0] === 'memory + PointNet' ? 'hi' : ''}"><td>${r[0]}</td>${r.slice(1).map(v => `<td>${v.toFixed(1)} %</td>`).join('')}</tr>`).join('');
    $$('th', tb).forEach(th => th.addEventListener('click', () => { sortK = +th.dataset.k; draw(); }));
  }
  draw();
}
function demoConfirm() {
  buttons($('#conf-sets'), D.confirm.map(c => c.label), i => {
    const c = D.confirm[i];
    bars($('#conf-chart'), [{ label: 'memory + PointNet', value: c.v[2], color: C.mp }, { label: 'PointNet64 xyz', value: c.v[1], color: C.px }, { label: 'memory', value: c.v[0], color: C.me }]);
  });
  let pol = 'mp', probe = 0;
  const probes = D.probes4;
  const pick = buttons($('#probe-sw'), probes.map(p => p.label), i => { probe = i; draw(); }, { cls: 'warm' });
  function draw() {
    const p = probes[probe], v = p[pol], n = probes[0][pol];
    if (!v) { bars($('#probe-chart'), [{ label: 'held-out', value: 0, color: C.grey, text: 'no memory to clear' }, { label: 'unseen families', value: 0, color: C.grey, text: '—' }]);
      $('#probe-take').textContent = 'PointNet64 xyz has no memory, so this probe does not apply.'; return; }
    bars($('#probe-chart'), [
      { label: 'held-out · normal', value: n[0], color: '#2a5a63' }, { label: 'held-out · probed', value: v[0], color: pol === 'mp' ? C.mp : C.px },
      { label: 'unseen · normal', value: n[1], color: '#2a5a63' }, { label: 'unseen · probed', value: v[1], color: pol === 'mp' ? C.mp : C.px }]);
    $('#probe-take').textContent = p.note;
  }
  pressGroup($('#probe-pol'), d => { pol = d.p; draw(); });
  buttons($('#fail-sets'), D.fail.map(f => f.label), i => {
    const f = D.fail[i];
    bars($('#fail-chart'), D.failCols.map((c, j) => ({ label: c, value: f.v[j], color: j === 0 ? C.mp : j < 3 ? C.geo : C.me })), { labelW: 260, domain: [0, 100] });
  });
  pick(0);
}
const BANKS = ['16', '64', '256', '1,024'];
function demoScale() {
  const draw = () => {
    const b = +$('#bank').value, str = $('#stretch').checked;
    const key = str ? 'stretch' : ['t16', 't64', 't256', 't1024'][b];
    if (str) $('#bank').value = 2;
    $('#bank-v').textContent = str ? '256, stretched' : BANKS[b];
    const v = D.bank[key];
    bars($('#bank-chart'), D.bankCols.map((c, j) => ({ label: c, value: v[j], color: j === 6 ? C.me : j === 7 ? '#2c5b8f' : C.mp })), { labelW: 250 });
    const d = v[0] - D.bank.t16[0];
    $('#bank-take').textContent = key === 't16' ? 'The 16-tool baseline, 10 seeds. Move the slider.' :
      `${fmt(d)} points on all 48 test tools against 16 tools${str ? '; +14.7 on the out-of-range tools against the normal 256-tool bank' : ''}. Three seeds per arm.`;
  };
  $('#bank').addEventListener('input', () => { $('#stretch').checked = false; draw(); });
  $('#stretch').addEventListener('change', draw); draw();
  const rank = () => {
    const on = $('#rank-sw').checked, k = on ? 1 : 0;
    bars($('#rank-chart'), [{ label: 'memory + PointNet', value: D.rank.mp[k], color: C.mp }, { label: 'PointNet64 xyz', value: D.rank.px[k], color: C.px }, { label: 'memory', value: D.rank.me[k], color: C.me }]);
    $('#rank-take').textContent = on ? 'With 256 tools the shape alone (75.8 %) is level with memory + PointNet (76.0 %); memory alone trails by 15. The 18-point gap closed: −17.4 [−24.4, −10.3].'
      : 'With 16 tools memory + PointNet leads both of its parts by about 18 points on all 48 test tools.';
  };
  $('#rank-sw').addEventListener('change', rank); rank();
  bars($('#scale-wait'), [
    { label: 'memory + PointNet, 16 tools', value: 88.1, color: '#2a5a63' }, { label: 'memory + PointNet, 256 tools', value: 86.0, color: C.mp },
    { label: 'memory, 16 tools', value: 71.7, color: '#7a3a22' }, { label: 'memory, 256 tools', value: 64.1, color: C.me }], { labelW: 290 });
  // coverage toggles on the theory slide
  const groups = new Set(['training', 'stretch', 'test']);
  const sec = $('#t-scale'), host = $('#cov-toggles');
  [['training', '16 training', '#3fd0e0'], ['bank64', '+48 → 64', '#3987e5'], ['bank256', '+192 → 256', '#5b6b80'], ['stretch', 'stretched 128', '#eb6834'], ['test', '48 test tools', '#e6edf3']].forEach(([g, t, c]) => {
    const b = Object.assign(document.createElement('button'), { className: 'btn leg' });
    b.innerHTML = `<span style="color:${c}">●</span> ${t}`;
    b.setAttribute('aria-pressed', groups.has(g));
    b.addEventListener('click', () => { groups.has(g) ? groups.delete(g) : groups.add(g); b.setAttribute('aria-pressed', groups.has(g)); sec.dispatchEvent(new CustomEvent('groups', { detail: groups })); });
    host.append(b);
  });
  const fire = () => sec.dispatchEvent(new CustomEvent('groups', { detail: groups }));
  sec.addEventListener('tabchange', fire); new MutationObserver(fire).observe(sec, { attributes: true, attributeFilter: ['class'] });
}
const WIN = [['1 step', '0.02 s'], ['5 steps', '0.1 s'], ['10 steps', '0.2 s'], ['25 steps', '0.5 s'], ['50 steps', '1 s'], ['100 steps', '2 s'], ['whole episode', '10 s']];
function demoUse() {
  let set = 'held';
  const draw = () => {
    const i = +$('#win').value, k = set === 'held' ? 0 : 1;
    $('#win-v').textContent = WIN[i].join(' · ');
    const mp = D.window.mp.normal[k] + (i < 6 ? D.window.mp.change[i][k] : 0);
    const me = D.window.me.normal[k] + (i < 6 ? D.window.me.change[i][k] : 0);
    bars($('#win-chart'), [{ label: 'memory + PointNet', value: mp, color: C.mp }, { label: 'memory', value: me, color: C.me }], { w: 520, labelW: 170 });
    const tl = $('#win-time'); tl.replaceChildren();
    const s = svg(520, 54, 'The memory window against the 10 s episode');
    const secs = [0.02, 0.1, 0.2, 0.5, 1, 2, 10][i];
    add(s, 'rect', { x: 10, y: 14, width: 500, height: 18, rx: 4, fill: '#16212d' });
    add(s, 'rect', { x: 10, y: 14, width: Math.max(3, 500 * secs / 10), height: 18, rx: 4, fill: C.mp });
    add(s, 'text', { x: 10, y: 50, 'font-size': 12, class: 'm', fill: C.muted }, 'the window it remembers, against the 10 s episode');
    tl.append(s);
    $('#win-take').textContent = i === 6 ? 'Normal evaluation: the memory is never cleared.' :
      `Memory + PointNet loses ${fmt(-D.window.mp.change[i][k])} points, memory ${fmt(-D.window.me.change[i][k])}. ` + (i >= 3 ? 'Told the shape, half a second is enough.' : 'Too short a memory breaks both.');
  };
  $('#win').addEventListener('input', draw);
  pressGroup($('#win-set'), d => { set = d.set; draw(); });
  const sec = $('#d-use');
  let reg = 0, rset = 'held';
  const regDraw = () => {
    const r = D.regions[reg], k = rset === 'held' ? 0 : 1;
    bars($('#reg-chart'), [{ label: 'PointNet64 xyz', value: r.px[k], color: C.px }, { label: 'memory + PointNet', value: r.mp[k], color: C.mp }], { domain: [-45, 10], unit: 'pts', w: 520, labelW: 170 });
    $('#reg-take').textContent = r.note; sec.dispatchEvent(new CustomEvent('region', { detail: r.key }));
  };
  buttons($('#reg-btn'), D.regions.map(r => r.label), i => { reg = i; regDraw(); });
  pressGroup($('#reg-set'), d => { rset = d.set; regDraw(); });
  sec.addEventListener('tabchange', e => { if (e.detail === 1) regDraw(); });
  const crit = () => {
    const tr = $('#crit-sw').checked, src = tr ? D.crit.trained : D.crit.untrained;
    bars($('#crit-chart'), ['head', 'support', 'tip'].map(r => ({ label: r, value: src[r], color: r === 'head' ? C.me : r === 'support' ? C.mp : C.ink, text: `${src[r].toFixed(2)} ×` })), { domain: [0, 2.6], unit: '', w: 520, labelW: 90 });
  };
  $('#crit-sw').addEventListener('change', crit); crit();
  // theory slide region buttons
  const tsec = $('#t-use');
  buttons($('#use-regions'), D.regions.map(r => r.label), i => tsec.dispatchEvent(new CustomEvent('region', { detail: D.regions[i].key })));
}
const PNAME = { px: 'PointNet64 xyz', mp: 'memory + PointNet', me: 'memory' };
function demoTools() {
  // Each bar averages the real analysis tools most similar to the designed one.
  const NEAR = 12, AX = ['length', 'lever', 'tip'], ID = { length: '#tl', lever: '#tv', tip: '#to' };
  const sd = Object.fromEntries(AX.map(a => { const v = T200.tools.map(t => t[a]), m = v.reduce((x, y) => x + y) / v.length; return [a, Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / v.length)]; }));
  const kinds = ['any', ...T200.ranges.support.map(r => r.label)];
  let kind = 'any';
  const similar = want => T200.tools.filter(t => kind === 'any' || t.support === kind)
    .map(t => ({ t, d: Math.hypot(...AX.map(a => (t[a] - want[a]) / sd[a])) })).sort((a, b) => a.d - b.d).slice(0, NEAR);
  const draw = () => {
    const want = Object.fromEntries(AX.map(a => [a, +$(ID[a]).value])), { length: len, lever: lev, tip } = want;
    AX.forEach(a => ($(ID[a] + '-v').textContent = want[a] + ' cm'));
    const near = similar(want), mean = p => near.reduce((s, { t }) => s + t[p], 0) / near.length;
    const v = { px: mean('px'), mp: mean('mp'), me: mean('me') }, [first, second] = Object.keys(v).sort((a, b) => v[b] - v[a]);
    bars($('#design-chart'), ['px', 'mp', 'me'].map(p => ({ label: PNAME[p], value: v[p], color: C[p] })), { w: 560, labelW: 170 });
    const span = a => { const x = near.map(({ t }) => t[a]); return `${Math.min(...x)}–${Math.max(...x)} cm`; };
    const far = near.reduce((s, n) => s + n.d, 0) / near.length > 1;
    $('#design-take').textContent = far ? 'No tool like this among the 200: the bars come from tools that differ clearly, so do not read much into them.'
      : v[first] - v[second] < 5 ? `${PNAME[first]} is highest, ${PNAME[second]} less than 5 points behind.` : `${PNAME[first]} leads by ${fmt(v[first] - v[second], 0)} points.`;
    $('#design-take').classList.toggle('warm', far);
    $('#design-note').textContent = `Each bar is the mean success on the ${near.length} most similar of the 200 real tools: length ${span('length')}, lever arm ${span('lever')}, tip offset ${span('tip')}. The sketch is illustrative.`;
    const el = $('#tool-sketch'); el.replaceChildren();
    const s = svg(260, 300, `Sketch of a tool ${len} cm long with ${lev} cm lever arm and ${tip} cm tip offset; illustrative`);
    const k = 8, x0 = 60, y0 = 24, tx = x0 + tip * k, ty = y0 + len * 8.6, mx = x0 + lev * k, at = (u, w) => [x0 + (mx - x0) * u, y0 + (ty - y0) * w];
    add(s, 'rect', { x: x0 - 20, y: y0 - 14, width: 40, height: 12, fill: C.grey, rx: 2 });
    const bend = { 'straight or none': [], '1 bend': [at(1, 0.55)], '2 bends': [at(0, 0.2), at(1, 0.55)], '3 bends': [at(0, 0.2), at(0.35, 0.45), at(1, 0.6)] }[kind] ?? [at(0, 0.2), at(1, 0.55)];
    const pts = [[x0, y0], ...bend, [tx, ty - 10]];
    if (kind === 'curved') add(s, 'path', { d: `M${x0} ${y0}C${x0} ${y0 + (ty - y0) * 0.5} ${mx + (mx - x0) * 0.3} ${y0 + (ty - y0) * 0.5} ${tx} ${ty - 10}`, fill: 'none', stroke: C.mp, 'stroke-width': 6 });
    else add(s, 'polyline', { points: pts.map(p => p.join(',')).join(' '), fill: 'none', stroke: C.mp, 'stroke-width': 6, 'stroke-linejoin': 'round' });
    add(s, 'rect', { x: tx - 18, y: ty - 12, width: 36, height: 20, rx: 4, fill: C.me });
    add(s, 'line', { x1: x0, x2: x0, y1: y0, y2: 296, stroke: '#3a4b5e', 'stroke-dasharray': '4 4' });
    add(s, 'text', { x: 8, y: 296, 'font-size': 11, class: 'm', fill: '#eda100' }, 'illustrative');
    el.append(s);
  };
  // The tip can never be further out than the lever arm: the slider being moved wins, the other follows.
  $('#tv').addEventListener('input', () => { if (+$('#to').value > +$('#tv').value) $('#to').value = $('#tv').value; draw(); });
  $('#to').addEventListener('input', () => { if (+$('#to').value > +$('#tv').value) $('#tv').value = $('#to').value; draw(); });
  $('#tl').addEventListener('input', draw);
  buttons($('#tool-kind'), kinds, i => { kind = kinds[i]; draw(); });

  // Who is best in which range of one parameter
  const NAMES = { support: 'support', length: 'length', lever: 'lever arm', tip: 'tip offset', width: 'tip width', mass: 'mass' };
  const low = (r, a, b) => (r[`${a}-${b}`] ? r[`${a}-${b}`][1] : -r[`${b}-${a}`][2]); // lower end of the interval of a minus b
  const range = name => {
    const el = $('#range-chart'); el.replaceChildren();
    const rows = T200.ranges[name], gw = 840 / rows.length, bw = 34, Y = v => 240 - v * 2.1;
    const s = svg(880, 306, `Success of the three policies per range of ${NAMES[name]}`);
    [0, 50, 100].forEach(v => { add(s, 'line', { x1: 30, x2: 870, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line }); add(s, 'text', { x: 24, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v); });
    rows.forEach((r, i) => {
      const mid = 34 + i * gw + gw / 2, order = ['px', 'mp', 'me'], best = [...order].sort((a, b) => r[b] - r[a])[0];
      const level = order.filter(p => p !== best && low(r, best, p) <= 0);
      order.forEach((p, q) => {
        const x = mid + (q - 1.5) * bw, strong = p === best || level.includes(p);
        add(s, 'rect', { x, y: Y(r[p]), width: bw - 3, height: r[p] * 2.1, fill: C[p], rx: 3, opacity: strong ? 1 : 0.4 });
        add(s, 'text', { x: x + bw / 2 - 1, y: Y(r[p]) - 6, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': p === best ? 800 : 400 }, r[p].toFixed(0));
      });
      add(s, 'text', { x: mid, y: 262, 'text-anchor': 'middle', 'font-size': 14 }, r.label);
      add(s, 'text', { x: mid, y: 280, 'text-anchor': 'middle', 'font-size': 11, class: 'm', fill: C.muted }, `${r.n} tools`);
    });
    el.append(s); $('#range-take').textContent = D.rangeTakes[name];
  };
  const params = Object.keys(NAMES);
  Object.entries(PNAME).forEach(([p, t]) => { const b = document.createElement('span'); b.className = 'lab'; b.innerHTML = `<span style="color:${C[p]}">●</span> ${t}`; $('#range-legend').append(b); });
  buttons($('#range-par'), params.map(p => NAMES[p]), i => range(params[i]));

  const shown = new Set(['px', 'mp', 'me']);
  const hd = () => { // grouped columns: one group per head, sorted by PointNet64 xyz
    const el = $('#head-chart'); el.replaceChildren();
    const heads = [...D.heads].sort((a, b) => b.v[1] - a.v[1]), pol = [['px', 1, C.px], ['mp', 0, C.mp], ['me', 2, C.me]].filter(([p]) => shown.has(p));
    const s = svg(880, 330, 'Success per head type for the selected policies'), gw = 840 / heads.length, bw = Math.min(18, (gw - 10) / pol.length);
    const Y = v => 270 - v * 2.4;
    [0, 50, 100].forEach(v => { add(s, 'line', { x1: 30, x2: 870, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line }); add(s, 'text', { x: 24, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v); });
    heads.forEach((h, i) => {
      const x0 = 34 + i * gw + (gw - bw * pol.length) / 2;
      pol.forEach(([, j, c], q) => add(s, 'rect', { x: x0 + q * bw, y: Y(h.v[j]), width: bw - 2, height: h.v[j] * 2.4, fill: c, rx: 2 }));
      add(s, 'text', { x: 34 + i * gw + gw / 2, y: 290, 'text-anchor': 'middle', 'font-size': 13 }, h.head);
      add(s, 'text', { x: 34 + i * gw + gw / 2, y: 308, 'text-anchor': 'middle', 'font-size': 11, class: 'm', fill: C.muted }, `${h.n} tools`);
    });
    el.append(s);
  };
  [['px', 'PointNet64 xyz'], ['mp', 'memory + PointNet'], ['me', 'memory']].forEach(([p, t]) => {
    const b = Object.assign(document.createElement('button'), { className: 'btn leg' }); b.setAttribute('aria-pressed', true);
    b.innerHTML = `<span style="color:${C[p]}">●</span> ${t}`;
    b.addEventListener('click', () => { if (shown.has(p) && shown.size > 1) shown.delete(p); else shown.add(p); b.setAttribute('aria-pressed', shown.has(p)); $('#head-chart')._sig = null; hd(); });
    $('#head-pol').append(b);
  });
  hd();
  let desc = 'length';
  const T = [0, 0.2, 0.6, 1, 2, 4, 9.8];
  const hs = () => {
    const i = +$('#hs').value; $('#hs-v').textContent = T[i] + ' s';
    const H = D.hidden[desc];
    bars($('#hs-chart'), [
      { label: 'memory · hidden state', value: Math.max(0, H.me[i][0]), color: C.me, text: 'R² ' + H.me[i][0].toFixed(2) },
      { label: 'memory · observation only', value: Math.max(0, H.me[i][1]), color: '#7a3a22', text: 'R² ' + H.me[i][1].toFixed(2) },
      { label: 'memory + PointNet · hidden', value: Math.max(0, H.mp[i][0]), color: C.mp, text: 'R² ' + H.mp[i][0].toFixed(2) },
      { label: 'memory + PointNet · observation', value: Math.max(0, H.mp[i][1]), color: '#2a5a63', text: 'R² ' + H.mp[i][1].toFixed(2) }], { domain: [0, 1], labelW: 280 });
    const me = H.me[i];
    $('#hs-take').textContent = `How well a linear read-out recovers the tool's ${desc === 'tip' ? 'tip offset' : desc === 'lever' ? 'lever arm' : 'length'} at ${T[i]} s (1 = perfectly). ` +
      (Math.abs(me[0] - me[1]) < 0.06 ? 'Memory’s hidden state holds about as much as the current observation alone.' : 'Here the hidden state and the observation differ.');
  };
  $('#hs').addEventListener('input', hs);
  pressGroup($('#hs-desc'), d => { desc = d.d; hs(); });
}
function checkB() {
  const draw = () => {
    const on = $('#cb-sw').checked, k = on ? 1 : 0;
    $('#cb-table').innerHTML = '<tr><th>tool set</th><th>memory + PointNet</th><th>PointNet64 xyz</th><th>memory</th></tr>' +
      D.bankCols.map((c, j) => {
        const v = ['mp', 'px', 'me'].map(p => D.cb[p][k][j]), best = Math.max(...v);
        return `<tr><td>${c}</td>${v.map(x => `<td style="color:${x === best ? 'var(--accent)' : 'inherit'}">${x.toFixed(1)} %</td>`).join('')}</tr>`;
      }).join('');
  };
  $('#cb-sw').addEventListener('change', draw); draw();
}
function recap() {
  $('#chain').innerHTML = D.chain.map(([n, a, b]) => `<li><span class="tag">${n}</span><div>${a}<small>left over: ${b}</small></div></li>`).join('');
}

/* ================= steps 08-11 ================= */
const BEST = '#9b7bff';
const POL = [['mp', 'memory + PointNet', C.mp], ['px', 'PointNet64 xyz', C.px], ['me', 'memory', C.me], ['best', 'best policy (v10)', BEST]];
const pts = v => (v > 0 ? '+' : '') + fmt(v);
const ci = ([d, lo, hi]) => `${pts(d)} [${pts(lo)}, ${pts(hi)}]`;

function progress() {
  const P = D.progress, el = $('#progress-chart'), s = svg(880, 340, P.map(p => `${p.label}: ${p.v} percent`).join('; '));
  const Y = v => 280 - v * 2.5, cols = [];
  [0, 25, 50, 75, 100].forEach(v => {
    add(s, 'line', { x1: 50, x2: 870, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line });
    add(s, 'text', { x: 42, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v + ' %');
  });
  const show = i => {
    cols.forEach((b, j) => b.setAttribute('opacity', i === j ? 1 : 0.5));
    $('#progress-take').textContent = P[i].note;
  };
  P.forEach((p, i) => {
    const x = 85 + i * 200, g = add(s, 'g', { style: 'cursor:pointer', tabindex: 0, role: 'button', 'aria-label': `${p.label}: ${p.v} percent` });
    cols.push(add(g, 'rect', { x, y: Y(p.v), width: 120, height: p.v * 2.5, rx: 4, fill: i === P.length - 1 ? BEST : C.mp }));
    add(g, 'text', { x: x + 60, y: Y(p.v) - 10, 'text-anchor': 'middle', 'font-size': 24, 'font-weight': 800 }, p.v.toFixed(0) + ' %');
    add(g, 'text', { x: x + 60, y: 304, 'text-anchor': 'middle', 'font-size': 15 }, p.label);
    add(g, 'text', { x: x + 60, y: 324, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'step ' + p.step);
    g.addEventListener('click', () => show(i));
    g.addEventListener('keydown', e => { if (e.key === 'Enter') show(i); });
  });
  el.append(s); show(P.length - 1);
}
function figPosture() {
  const s = svg(560, 380, 'Side view of three starts: the standard start, the same start moved up, and the same start moved back; illustrative');
  [['own start', 0, 0, C.mp], ['moved up', 0, -70, C.me], ['moved back', -55, 0, C.geo]].forEach(([t, dx, dy, c], i) => {
    const x = 90 + i * 190, floor = 300, mx = x + dx, my = 190 + dy;
    add(s, 'line', { x1: x - 85, x2: x + 85, y1: floor, y2: floor, stroke: C.line, 'stroke-width': 2 });
    add(s, 'rect', { x: x + 28, y: floor - 22, width: 44, height: 22, rx: 3, fill: C.me });
    if (i) add(s, 'path', { d: `M${x} 190 v84`, stroke: '#3a4b5e', 'stroke-width': 8, 'stroke-dasharray': '6 5', fill: 'none' });
    add(s, 'rect', { x: mx - 20, y: my - 14, width: 40, height: 14, rx: 2, fill: C.grey });
    add(s, 'path', { d: `M${mx} ${my} v84`, stroke: c, 'stroke-width': 9, 'stroke-linecap': 'round', fill: 'none' });
    if (i === 1) arrow(s, x + 34, 190, x + 34, 128, c);
    if (i === 2) arrow(s, x, 155, x - 48, 155, c);
    add(s, 'text', { x, y: 330, 'text-anchor': 'middle', 'font-size': 15, fill: c }, t);
    add(s, 'text', { x, y: 350, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, ['as in training', 'looks like a longer tool', 'just as far from the usual start'][i]);
  });
  add(s, 'text', { x: 10, y: 24, 'font-size': 13, class: 'm', fill: '#eda100' }, 'illustrative side view');
  $('#fig-posture').append(s);
}
function figTrain() {
  const s = svg(560, 390, 'The policy sees the state and the tool points; only during training, a critic also sees the exact path error, the path ahead and the tool measurements. The curriculum tightens the limit from 3.5 to 2.5 cm');
  add(s, 'text', { x: 10, y: 22, 'font-size': 14, class: 'm', fill: C.mp }, 'the policy (training and test)');
  boxes(s, [[10, 200, 'state + 64 tool points', C.line], [250, 150, 'PointNet + LSTM', C.mp], [450, 100, 'action', C.line]], 34, 58);
  arrow(s, 210, 63, 248, 63); arrow(s, 400, 63, 448, 63);
  add(s, 'text', { x: 10, y: 128, 'font-size': 14, class: 'm', fill: BEST }, 'the critic (training only)');
  boxes(s, [[10, 200, 'the same, plus', C.line, 'path error, path ahead, tool size'], [250, 150, 'critic', BEST], [450, 100, 'how good?', C.line]], 140, 66);
  arrow(s, 210, 173, 248, 173); arrow(s, 400, 173, 448, 173);
  add(s, 'text', { x: 10, y: 248, 'font-size': 14, class: 'm', fill: C.rma }, 'the curriculum: how far off the path ends an episode');
  ['3.5', '3.25', '3.0', '2.75', '2.5'].forEach((t, i) => {
    add(s, 'rect', { x: 10 + i * 110, y: 264 + i * 12, width: 100, height: 92 - i * 12, rx: 6, fill: '#111a24', stroke: i === 4 ? C.rma : C.line, 'stroke-width': 2 });
    add(s, 'text', { x: 60 + i * 110, y: 342, 'text-anchor': 'middle', 'font-size': 16 }, t + ' cm');
  });
  add(s, 'text', { x: 500, y: 378, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, 'the success rule');
  $('#fig-train').append(s);
}
/** Footprint of a pushed object at cx, cy; k px per cm, shapes as in probes.OBJECTS. */
function footprint(s, o, cx, cy, k, attrs) {
  if (o.r) return add(s, 'circle', { cx, cy, r: o.r * k, ...attrs });
  if (o.w) return add(s, 'rect', { x: cx - o.w * k / 2, y: cy - o.h * k / 2, width: o.w * k, height: o.h * k, ...attrs });
  return add(s, 'polygon', { points: [...Array(6)].map((_, i) => [cx + o.hex * k * Math.cos(i * Math.PI / 3), cy + o.hex * k * Math.sin(i * Math.PI / 3)].join(',')).join(' '), ...attrs });
}
function figObjects() {
  const s = svg(560, 400, 'The nine other objects from above, to scale, next to the training disk');
  [{ label: 'training disk', r: 3 }, ...D.objects].forEach((o, i) => {
    const x = 70 + (i % 4) * 140, y = 60 + Math.floor(i / 4) * 130;
    footprint(s, o, x, y, 10, { fill: i ? '#24384a' : C.me, stroke: i ? C.mp : C.me, 'stroke-width': 2 });
    add(s, 'text', { x, y: y + 60, 'text-anchor': 'middle', 'font-size': 13 }, o.label);
  });
  add(s, 'text', { x: 420, y: 325, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'from above, to scale');
  $('#fig-objects').append(s);
}
function demoPosture() {
  pressGroup($('#post-ver'), d => {
    const V = D.posture[d.v];
    bars($('#post-chart'), POL.slice(0, 3).flatMap(([k, n, c]) => [
      { label: n + ' · own start', value: V[k][0], color: c }, { label: n + ' · shared', value: V[k][1], color: c + '88' }]), { labelW: 260, rowH: 34 });
    $('#post-take').textContent = V.note;
  });
  let dir = 'raise';
  const draw = () => {
    const i = +$('#off').value, V = D.offsets[dir]; $('#off-v').textContent = [3, 6, 9][i] + ' cm';
    bars($('#off-chart'), POL.slice(0, 3).map(([k, n, c]) => ({ label: n, value: V[k][i][0], color: c, text: ci(V[k][i]) })), { domain: [-70, 8], w: 860, labelW: 190 });
    $('#off-take').textContent = {
      raise: ['3 cm up costs the two policies that know the shape nothing measurable. Memory alone loses 22 points, but its seeds disagree widely.',
        '6 cm up costs every policy something, memory alone by far the most.', '9 cm up is hard for every policy, even for the control that is told the shape.'],
      back: ['3 cm back costs almost nothing.', '6 cm back costs the two policies that know the shape 4–5 points, and memory alone 10.',
        '9 cm back costs 10–16 points, less than 9 cm up for every policy.'],
    }[dir][i];
  };
  $('#off').addEventListener('input', draw); pressGroup($('#off-dir'), d => { dir = d.d; draw(); });
  let desc = 'length'; const T = [0, 0.6, 1, 2, 4, 9.8], own = [0, 2, 3, 4, 5, 6];
  const sh = () => {
    const i = +$('#sh').value; $('#sh-v').textContent = T[i] + ' s';
    const a = D.hidden[desc].me[own[i]][0], b = D.hiddenShared[desc][i];
    bars($('#sh-chart'), [{ label: 'own start (step 07)', value: Math.max(0, a), color: C.me, text: 'R² ' + fmt(a, 2) },
      { label: 'one start for all', value: Math.max(0, b), color: '#b9532a', text: 'R² ' + fmt(b, 2) }], { domain: [0, 1], labelW: 200 });
  };
  $('#sh').addEventListener('input', sh); pressGroup($('#sh-desc'), d => { desc = d.d; sh(); });
}
function demoTrain() {
  const draw = () => {
    const pc = $('#tr-pc').checked, tc = $('#tr-tc').checked, k = pc && tc ? 'both' : pc ? 'critic' : tc ? 'curriculum' : 'base', v = D.train[k];
    bars($('#tr-chart'), D.bankCols.map((c, j) => ({ label: c, value: v[j], color: j === 7 ? '#2c5b8f' : k === 'base' ? C.mp : BEST })), { labelW: 250 });
    $('#tr-take').textContent = { base: 'The starting point: memory + PointNet on the stretched 256-tool bank, 82.1 %.', critic: 'The critic alone: 86.2 % on all 48 tools, +4.1.',
      curriculum: 'The curriculum alone: 87.0 %, +4.9.', both: 'Both together: 89.4 %, +7.3, the best result of the project.' }[k];
  };
  $('#tr-pc').addEventListener('change', draw); $('#tr-tc').addEventListener('change', draw); draw();
  pressGroup($('#tr-ci'), d => {
    bars($('#tr-ci-chart'), D.trainCI.map(r => ({ label: r.label, value: r.d, color: r[d.k][0] > 0 ? BEST : C.grey, text: ci([r.d, ...r[d.k]]) })), { domain: [0, 14], w: 860, labelW: 210 });
    $('#tr-ci-take').textContent = d.k === 'seeds' ? 'By the planned test, all three help: every interval excludes zero.'
      : 'If the 48 tools are resampled too, only the combination stays clear of zero. Each change alone is a likely gain, not an established one.';
  });
  const fail = () => {
    const on = $('#tr-fail-sw').checked;
    bars($('#tr-fail'), D.trainFail.map(([l, a, b]) => ({ label: l, value: on ? b : a, color: on ? BEST : C.mp })), { domain: [0, 8], labelW: 260 });
  };
  $('#tr-fail-sw').addEventListener('change', fail); fail();
  const L = [3.5, 3.25, 3, 2.75, 2.5]; let lv = 0;
  const cur = () => {
    const el = $('#cur-chart'), s = svg(760, 190, `Curriculum level ${lv} of 4: the limit is ${L[lv]} cm`);
    add(s, 'rect', { x: 20, y: 80 - L[lv] * 18, width: 480, height: L[lv] * 36, rx: 8, fill: '#16313a' });
    add(s, 'rect', { x: 20, y: 35, width: 480, height: 90, rx: 8, fill: 'none', stroke: C.rma, 'stroke-width': 2, 'stroke-dasharray': '6 5' });
    add(s, 'line', { x1: 20, x2: 500, y1: 80, y2: 80, stroke: C.mp, 'stroke-width': 2 });
    add(s, 'text', { x: 530, y: 74, 'font-size': 30, 'font-weight': 800, fill: C.mp }, `± ${L[lv]} cm`);
    add(s, 'text', { x: 530, y: 100, 'font-size': 14, fill: C.muted }, `level ${lv} of 4`);
    add(s, 'text', { x: 20, y: 176, 'font-size': 12, class: 'm', fill: C.muted }, 'shaded: this world’s limit · dashed: the 2.5 cm success rule');
    el.replaceChildren(s);
  };
  $('#cur-ok').addEventListener('click', () => { lv = Math.min(4, lv + 1); cur(); });
  $('#cur-bad').addEventListener('click', () => { lv = Math.max(0, lv - 1); cur(); }); cur();
}
function demoObjects() {
  const O = D.objects;
  buttons($('#obj-btn'), O.map(o => o.label), i => {
    const o = O[i], s = svg(260, 220, `${o.label} from above, with the training disk dashed`);
    footprint(s, o, 130, 100, 20, { fill: '#24384a', stroke: C.mp, 'stroke-width': 2 });
    footprint(s, { r: 3 }, 130, 100, 20, { fill: 'none', stroke: C.me, 'stroke-width': 2, 'stroke-dasharray': '5 5' });
    add(s, 'text', { x: 130, y: 212, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'dashed: the training disk');
    $('#obj-sketch').replaceChildren(s);
    bars($('#obj-chart'), POL.map(([, n, c], k) => ({ label: n, value: o.v[k], color: c })), { domain: [-46, 14], unit: 'pts', w: 620, labelW: 180 });
    $('#obj-take').textContent = o.note;
  });
  const s = svg(880, 60 + O.length * 36, 'Heatmap of the change in success per object and policy');
  POL.forEach(([, n], j) => add(s, 'text', { x: 265 + j * 155, y: 26, 'text-anchor': 'middle', 'font-size': 14 }, n));
  O.forEach((o, i) => {
    add(s, 'text', { x: 175, y: 64 + i * 36, 'text-anchor': 'end', 'font-size': 14 }, o.label);
    o.v.forEach((v, j) => {
      add(s, 'rect', { x: 190 + j * 155, y: 42 + i * 36, width: 150, height: 32, rx: 4, fill: v < 0 ? C.me : C.px, 'fill-opacity': 0.08 + 0.8 * Math.min(1, Math.abs(v) / 26) });
      add(s, 'text', { x: 265 + j * 155, y: 64 + i * 36, 'text-anchor': 'middle', 'font-size': 14, class: 'm' }, pts(v));
    });
  });
  $('#obj-heat').append(s);
  bars($('#obj-mem'), D.objectMemory.map(([l, ...v]) => ({ label: l, value: v[0], color: v[1] > 0 || v[2] < 0 ? C.me : C.grey, text: ci(v) })), { domain: [-8, 4], w: 860, labelW: 240 });
}
const ARM = { 'v10 best': ['best policy (v10)', BEST], stretched: ['same, before v10', C.mp], pointnet64_xyz: ['PointNet64 xyz', C.px], memory: ['memory', C.me] };
function demoNovel() {
  const sec = $('#d-novel'), grid = $('#nov-grid'), info = $('#nov-info');
  const picture = t => Object.assign(new Image(), { src: 'data:image/webp;base64,' + t.img, alt: `${t.name} (${t.seed})` });
  const fams = new Map();
  for (const t of novel) if (t.group !== 'Everyday tools') { const k = t.group === 'Control' ? 'ordinary' : t.name; if (!fams.has(k)) fams.set(k, t); }
  novel.filter(t => t.group === 'Everyday tools').slice(0, 4).forEach(t => fams.set(t.name, t));
  const fig = Object.assign(document.createElement('div'), { className: 'fams' });
  fams.forEach((t, k) => {
    const f = document.createElement('figure');
    f.append(picture(t), Object.assign(document.createElement('figcaption'), { textContent: k })); fig.append(f);
  });
  $('#fig-novel').append(fig);
  let last = '';
  const btns = novel.map((t, i) => {
    if (t.group !== last) grid.append(Object.assign(document.createElement('p'), { className: 'lab', textContent: (last = t.group) }));
    const b = Object.assign(document.createElement('button'), { title: `${t.name} (${t.seed})` });
    b.append(picture(t)); b.addEventListener('click', () => pick(i)); grid.append(b); return b;
  });
  function pick(i) {
    const t = novel[i], c = Object.assign(document.createElement('div'), { className: 'chart' });
    btns.forEach((b, j) => b.setAttribute('aria-pressed', i === j));
    sec.dispatchEvent(new CustomEvent('tool', { detail: i }));
    info.replaceChildren(Object.assign(document.createElement('h3'), { textContent: `${t.name} · tool ${t.seed}` }), c);
    bars(c, Object.entries(ARM).map(([a, [n, color]]) => ({ label: n, value: 100 * R.per_tool[t.seed][a], color })), { w: 520, labelW: 170, rowH: 30, dec: 0 });
  }
  pick(0);
  const pct = d => [d.difference, d.low, d.high].map(x => 100 * x);
  buttons($('#nov-pol'), Object.values(ARM).map(a => a[0]), i => {
    const [a, [n, color]] = Object.entries(ARM)[i];
    bars($('#nov-group'), Object.entries(R.success[a]).map(([g, v]) => ({ label: g, value: 100 * v.mean, color: g === 'Control' ? C.grey : color })), { w: 520, labelW: 140 });
    $('#nov-group-take').textContent = `${n}, each group minus the control (points, 95 % interval over seeds and tools). `
      + Object.entries(R.drop[a]).map(([g, d]) => `${g}: ${ci(pct(d))}, ${d.high < 0 ? 'harder' : 'not clearly harder'}`).join('. ') + '.';
  });
  const G = Object.entries(R.comparison), planned = G.find(([k]) => k.startsWith('all'))[1];
  bars($('#nov-gain'), G.map(([k, v]) => ({ label: k, value: 100 * v.seeds.difference, color: v.seeds.excludes_zero ? BEST : C.grey, text: ci(pct(v.seeds)) })), { domain: [-15, 35], w: 640, labelW: 140 });
  $('#nov-gain-take').textContent = (planned.seeds.low > 0 ? 'The better training also helps on tools unlike the training ones' : 'The gain of the better training is not established on tools unlike the training ones')
    + (planned.seeds_and_tools.low > 0 ? ', and this holds when the tools are resampled too.' : '; it is not robust to resampling the tools.')
    + ' Shown: best policy minus the same policy before v10, points, 95 % interval over seeds.';
  const s = svg(560, 330, 'Success of the best policy against the shape distance of each new tool'), mx = Math.max(...novel.map(t => t.distance)) * 1.05;
  const X = v => 50 + v / mx * 490, Y = v => 270 - v * 250, GC = { Control: C.grey, 'New heads': C.geo, 'New structure': C.me, 'Everyday tools': C.rma };
  [0, 0.5, 1].forEach(v => {
    add(s, 'line', { x1: 50, x2: 550, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line });
    add(s, 'text', { x: 44, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, 100 * v + ' %');
  });
  novel.forEach(t => {
    const v = R.per_tool[t.seed]['v10 best'], c = add(s, 'circle', { cx: X(t.distance), cy: Y(v), r: 6, fill: GC[t.group], stroke: '#0b1016' });
    add(c, 'title', {}, `${t.name} (${t.seed}): ${(100 * v).toFixed(0)} %`);
  });
  Object.entries(GC).forEach(([k, c], i) => {
    add(s, 'circle', { cx: 60 + i * 130, cy: 316, r: 5, fill: c }); add(s, 'text', { x: 70 + i * 130, y: 320, 'font-size': 12 }, k);
  });
  add(s, 'text', { x: 550, y: 290, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, 'further from the training tools →');
  $('#nov-dist').append(s);
  const r = R.novelty['v10 best'];
  $('#nov-dist-take').textContent = `Best policy, one dot per tool. Rank correlation between distance and success: ${fmt(r.rho, 2)} (p = ${r.p.toFixed(2)}). Being far from the training tools does not predict failure here.`;
}
/** Videos play only while their section is on screen. */
function playVideos(sec) {
  for (const v of $$('video')) if (v.closest('section') === sec && !reduce) v.play().catch(() => {}); else v.pause();
}

/* ================= start (last) ================= */
figPath(); figThree(); figPointNet(); figBoth(); figConfirm(); figTree(); figPosture(); figTrain(); figObjects();
demoRule(); demoThree(); demoPointNet(); demoAblate(); demoBoth(); board(); demoConfirm(); demoScale(); demoUse(); demoTools(); progress(); demoPosture(); demoTrain(); demoObjects(); demoNovel(); checkB(); recap();
$$('[data-ev]').forEach(b => b.addEventListener('click', () => b.closest('section').dispatchEvent(new CustomEvent(b.dataset.ev))));
const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && activate(e.target)), { rootMargin: '-50% 0px -50% 0px' });
sections.forEach(s => io.observe(s));
activate(document.getElementById(location.hash.slice(1)) || sections[0]);
