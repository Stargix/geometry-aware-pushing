import * as THREE from 'three';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import geo from '../data/geometry.json';
import novel from '../data/novel.json';
import R from '../data/novel_results.json'; // analyze_novel_tools.py --out
import T200 from '../data/tools200.json';
import solids from '../data/meshes.json';
import D from './data.js';
import GUIDE from './guide.js';

const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const sections = [...document.querySelectorAll('section.sec')];
const rail = document.querySelector('.rail');
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const C = { mp: '#3fd0e0', px: '#3987e5', me: '#eb6834', blind: '#7f8fa3', geo: '#eda100', rma: '#1fbf85', grey: '#7f8fa3', ink: '#e6edf3', muted: '#8d9cb0', line: '#243241' };
const NAME = { mp: 'shape + memory', px: 'shape alone', me: 'memory alone', final: 'final robot', blind: 'knows nothing', list: 'fixed shape list' };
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
let goal = 0, goalTime = -1e9; // fast repeated presses count from the slide already headed for
function go(d) {
  const now = performance.now(), from = now - goalTime < 700 ? goal : sections.indexOf(current);
  goal = Math.max(0, Math.min(sections.length - 1, from + d)); goalTime = now;
  sections[goal].scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' });
}
let tabbed = false; // focus was moved with Tab: then Space and Enter belong to the focused control, not to the slides
addEventListener('pointerdown', () => (tabbed = false), true);
addEventListener('keydown', e => {
  const k = e.key, at = e.target;
  if (k === 'Tab') tabbed = true;
  if (e.metaKey || e.ctrlKey || e.altKey || at.closest('textarea,select,video,[contenteditable]')) return;
  if (at.matches('input[type=range]') && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(k)) return; // these move the slider
  if (k === ' ' && tabbed && at.closest('button,input,a,[role=button]')) return;
  const map = { ArrowDown: () => go(1), PageDown: () => go(1), ArrowUp: () => go(-1), PageUp: () => go(-1),
    ArrowRight: () => stepTab(1), ArrowLeft: () => stepTab(-1), ' ': () => go(e.shiftKey ? -1 : 1), s: () => setSolid(!solid), S: () => setSolid(!solid) };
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
/** A tool's dots in scene units: tool axis (+z in the mount frame) points down, centred, about 4.4 units tall. place: cm, mount frame. */
function toolUnits(seed) {
  const c = geo.clouds[seed], p = c.xyz;
  const mean = [0, 1, 2].map(k => p.reduce((s, q) => s + q[k], 0) / p.length);
  const ext = Math.max(...[0, 1, 2].map(k => Math.max(...p.map(q => q[k])) - Math.min(...p.map(q => q[k]))));
  const s = 4.4 / ext, place = q => [(q[0] - mean[0]) * s, -(q[2] - mean[2]) * s, (q[1] - mean[1]) * s];
  return { c, place, pts: p.map(place), origin: place([0, 0, 0]) };
}
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
/** The same tool as a solid (data/make_meshes.py). paint((head, tip) => colour) colours its regions. */
function solidObj(seed, place, colour) {
  const m = solids.meshes[seed], v = new Int16Array(bytes(m.v).buffer), f = new Uint16Array(bytes(m.f).buffer), r = bytes(m.r);
  const pos = new Float32Array(f.length * 3);
  f.forEach((k, j) => pos.set(place([v[3 * k] / 100, v[3 * k + 1] / 100, v[3 * k + 2] / 100]), 3 * j));
  let g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g = toCreasedNormals(g, 0.6);
  const c = new THREE.BufferAttribute(new Float32Array(f.length * 3), 3); g.setAttribute('color', c);
  const o = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
  o.paint = fn => { for (let j = 0; j < f.length; j++) c.setXYZ(j, ...col(fn(r[(j / 3) | 0] & 1, r[(j / 3) | 0] & 2)).toArray()); c.needsUpdate = true; };
  o.paint(colour); return o;
}
/** One choice for every slide: the point cloud, as the robot gets the tool, or the solid object. */
let solid = false; const viewers = [], viewSwitches = [];
function setSolid(on) { solid = on; labelLayer.classList.toggle('on-solid', on); viewers.forEach(f => f(on)); viewSwitches.forEach(i => (i.checked = on)); }
function onView(f) { viewers.push(f); f(solid); }
function viewSwitch(stage) {
  const l = Object.assign(document.createElement('label'), { className: 'switch view', innerHTML: 'point cloud <input type="checkbox" aria-label="Show the solid object instead of the point cloud"> solid object' });
  const i = l.querySelector('input'); viewSwitches.push(i); i.addEventListener('change', () => setSolid(i.checked)); stage.append(l);
}
const col = h => new THREE.Color(h);

function makeScene(builder, sec) {
  const scene = new THREE.Scene(), group = new THREE.Group(); scene.add(group);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x50657c, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(3, 5, 6); scene.add(key);
  const labels = [];
  const label = (text, obj, cls = '') => {
    const el = Object.assign(document.createElement('span'), { className: 'lbl ' + cls, textContent: text });
    labels.push({ el, obj }); return el;
  };
  const update = builder({ THREE, group, label, sec }) || (() => {});
  const x = sec.dataset.scene === 'regions' ? -0.4 : 0.22; // seen from below, so that the tip shows
  return { scene, group, labels, update, rot: { x, y: 0.5 }, home: { x, y: 0.5 }, vel: { x: 0, y: 0 } };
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
  for (const ev of ['pointerup', 'pointercancel']) c.addEventListener(ev, () => (drag = null));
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
    for (const l of active.labels) {
      const { el, obj } = l, half = (l.w ||= el.offsetWidth) / 2 + 4; // keeps the text inside the picture
      obj.getWorldPosition(v).project(camera);
      el.style.transform = `translate(${Math.max(half, Math.min(w - half, ((v.x + 1) / 2) * w))}px,${Math.max(30, Math.min(h - 6, ((1 - v.y) / 2) * h))}px) translate(-50%,-160%)`;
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
    const { c, pts, place, origin } = toolUnits(sec.dataset.tool), colour = head => (head ? C.me : C.mp);
    const cloud = pointsObj(THREE, pts.flat(), pts.flatMap((_, i) => col(colour(c.head[i])).toArray()), 0.075);
    const body = solidObj(sec.dataset.tool, place, colour); group.add(cloud, body);
    onView(on => { cloud.visible = !on; body.visible = on; });
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.12, 32), new THREE.MeshStandardMaterial({ color: 0x7f8fa3 }));
    m.position.set(...origin); group.add(m);
    label('fixed to the wrist', m, 'dim');
    label('head', anchor(THREE, group, centroid(pts, i => c.head[i])), 'warm');
    label('support', anchor(THREE, group, centroid(pts, i => !c.head[i])), 'acc');
  },
  resample({ THREE, group, sec }) {
    const { c, pts, place } = toolUnits(sec.dataset.tool);
    const cloud = pointsObj(THREE, pts.flat(), pts.flatMap(() => col('#5f7f9f').toArray()), 0.07), body = solidObj(sec.dataset.tool, place, () => '#46607a');
    group.add(cloud, body); onView(on => { cloud.visible = !on; body.visible = on; });
    const pick = pointsObj(THREE, new Array(64 * 3).fill(0), new Array(64 * 3).fill(1), 0.2);
    pick.frustumCulled = false; group.add(pick);
    const pos = pick.geometry.attributes.position, colr = pick.geometry.attributes.color;
    let seed = 1;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    function draw() {
      const idx = [...pts.keys()]; // the first 64 of a fair shuffle
      for (let j = 0; j < 64; j++) { const k = j + Math.floor(rnd() * (idx.length - j)); [idx[j], idx[k]] = [idx[k], idx[j]]; }
      idx.slice(0, 64).forEach((k, j) => { pos.setXYZ(j, ...pts[k]); colr.setXYZ(j, ...col(c.head[k] ? C.me : C.mp).toArray()); });
      pos.needsUpdate = colr.needsUpdate = true;
    }
    draw();
    sec.addEventListener('redraw', draw);
  },
  regions({ THREE, group, label, sec }) {
    const { c, pts, place } = toolUnits(sec.dataset.tool);
    const keep = { all: () => true, head: h => h, support: h => !h, tip: (h, e) => e, notip: (h, e) => !e };
    const colour = r => (h, e) => (!keep[r](h, e) ? '#1c2733' : r === 'tip' ? C.ink : h ? C.me : C.mp);
    const cloud = pointsObj(THREE, pts.flat(), new Array(pts.length * 3).fill(1), 0.085), body = solidObj(sec.dataset.tool, place, colour('all'));
    group.add(cloud, body); onView(on => { cloud.visible = !on; body.visible = on; });
    const colr = cloud.geometry.attributes.color;
    let region = 'all';
    function show(r) {
      body.paint(colour(r)); pts.forEach((_, i) => colr.setXYZ(i, ...col(colour(r)(c.head[i], c.tip[i])).toArray()));
      colr.needsUpdate = true;
    }
    show('all');
    sec.addEventListener('region', e => show((region = e.detail)));
    sec.addEventListener('tabchange', e => show(e.detail === 1 ? region : 'all'));
    label('head', anchor(THREE, group, centroid(pts, i => c.head[i])), 'warm');
    label('last 2 cm', anchor(THREE, group, centroid(pts, i => c.tip[i])), '');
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
    const ax = new THREE.LineBasicMaterial({ color: 0x3a4b5e }); group.scale.setScalar(0.85);
    const o = [-2.2, -2.2, -2.2];
    [[2.2, -2.2, -2.2], [-2.2, 2.2, -2.2], [-2.2, -2.2, 2.2]].forEach(e =>
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...o), new THREE.Vector3(...e)]), ax)));
    label(`length, ${lo[0].toFixed(0)} to ${hi[0].toFixed(0)} cm`, anchor(THREE, group, [2.2, -2.2, -2.2]), 'dim');
    label(`sideways reach, up to ${hi[1].toFixed(0)} cm`, anchor(THREE, group, [-2.2, 2.2, -2.2]), 'dim');
    label(`tip off-centre, up to ${hi[2].toFixed(0)} cm`, anchor(THREE, group, [-2.2, -2.2, 2.2]), 'dim');
    sec.addEventListener('groups', e => Object.entries(objs).forEach(([g, ob]) => (ob.visible = e.detail.has(g))));
  },
  novel({ THREE, group, label, sec }) {
    const n = novel[0].xyz.length / 3, p = pointsObj(THREE, new Array(n * 3).fill(0), Array(n).fill(col(C.mp).toArray()).flat(), 0.12); group.add(p);
    p.frustumCulled = false;
    const pos = p.geometry.attributes.position, bodies = new Map();
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.12, 32), new THREE.MeshStandardMaterial({ color: 0x7f8fa3 })); group.add(m);
    label('fixed to the wrist', m, 'dim');
    let now = 0;
    const view = () => { p.visible = !solid; bodies.forEach((b, i) => (b.visible = solid && i === now)); };
    const show = i => {
      const x = novel[i].xyz, lo = [0, 0, 0], hi = [0, 0, 0]; // starts at the mount, so it stays in the picture
      x.forEach((v, j) => { lo[j % 3] = Math.min(lo[j % 3], v); hi[j % 3] = Math.max(hi[j % 3], v); });
      const s = 4.4 / Math.max(...hi.map((h, k) => h - lo[k])), c = hi.map((h, k) => (h + lo[k]) / 2); // mm
      const place = q => [(q[0] - c[0]) * s, -(q[2] - c[2]) * s, (q[1] - c[1]) * s];
      for (let j = 0; j < n; j++) pos.setXYZ(j, ...place([x[3 * j], x[3 * j + 1], x[3 * j + 2]]));
      pos.needsUpdate = true; m.position.set(...place([0, 0, 0]));
      if (!bodies.has(i)) { const b = solidObj(novel[i].seed, q => place(q.map(v => 10 * v)), () => C.mp); bodies.set(i, b); group.add(b); }
      now = i; view();
    };
    show(Math.max(0, $$('#nov-grid button').findIndex(b => b.getAttribute('aria-pressed') === 'true')));
    sec.addEventListener('tool', e => show(e.detail)); onView(view);
  },
};

/* ================= 2D figures for theory sections ================= */
function figPath() {
  const s = svg(560, 380, 'A curved path with four marks and the 2.5 cm band around it; illustrative');
  const d = 'M 60 300 C 180 300 220 120 360 120 S 500 220 520 80';
  add(s, 'path', { d, fill: 'none', stroke: '#16313a', 'stroke-width': 46, 'stroke-linecap': 'round' });
  const line = add(s, 'path', { d, fill: 'none', stroke: C.mp, 'stroke-width': 3, 'stroke-dasharray': '8 6' });
  $('#fig-path').append(s);
  [1, 2, 3, 4].forEach(i => {
    const { x, y } = line.getPointAtLength(line.getTotalLength() * i / 4);
    add(s, 'circle', { cx: x, cy: y, r: 8, fill: C.line, stroke: C.ink, 'stroke-width': 2 });
    add(s, 'text', { x, y: y - 32, 'text-anchor': 'middle', 'font-size': 13, class: 'm', fill: C.muted }, `mark ${i}`);
  });
  add(s, 'circle', { cx: 60, cy: 300, r: 16, fill: C.me });
  add(s, 'text', { x: 60, y: 340, 'text-anchor': 'middle', 'font-size': 14 }, 'disk');
  add(s, 'text', { x: 290, y: 250, 'font-size': 14, fill: C.muted }, 'shaded: the disk may stray 2.5 cm');
  add(s, 'text', { x: 20, y: 30, 'font-size': 13, class: 'm', fill: '#eda100' }, 'illustrative path');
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
  const s = svg(560, 400, 'What each robot knows: the first only where arm, disk and path are, the second also its own past, the third also 64 dots on the tool');
  [[NAME.blind, C.blind, 'arm, disk and path', 'decides'], [NAME.me, C.me, 'the same + its own past', 'remembers, decides'], [NAME.list, C.geo, 'the same + 64 dots', 'decides']].forEach(([n, c, inp, net], i) => {
    const y = 30 + i * 125;
    boxes(s, [[10, 200, inp, C.line], [260, 170, net, c], [470, 80, 'moves', C.line]], y, 70);
    arrow(s, 210, y + 35, 258, y + 35); arrow(s, 430, y + 35, 468, y + 35);
    add(s, 'text', { x: 260, y: y - 6, 'font-size': 14, fill: c, class: 'm' }, n);
    if (i === 1) add(s, 'path', { d: `M 330 ${y + 70} q 15 28 30 0`, fill: 'none', stroke: c, 'stroke-width': 2 });
  });
  $('#fig-three').append(s);
}
function figPointNet() {
  const s = svg(560, 400, 'The shape reader applies the same rules to every dot, keeps the largest values and gets a short summary. The shape guesser: a teacher sees the shape, a student guesses the summary from its past');
  add(s, 'text', { x: 10, y: 22, 'font-size': 14, class: 'm', fill: C.px }, 'the shape reader');
  for (let i = 0; i < 4; i++) { add(s, 'circle', { cx: 30, cy: 50 + i * 30, r: 7, fill: C.px }); arrow(s, 40, 50 + i * 30, 90, 50 + i * 30); }
  boxes(s, [[92, 130, 'same rules', C.px, 'for every dot'], [260, 110, 'keeps the', C.px, 'largest values'], [408, 142, 'short summary', C.px, 'of the shape']], 60, 70);
  arrow(s, 222, 95, 258, 95); arrow(s, 370, 95, 406, 95);
  add(s, 'text', { x: 10, y: 222, 'font-size': 14, class: 'm', fill: C.rma }, 'the shape guesser');
  boxes(s, [[10, 160, 'teacher', C.line, 'sees the shape'], [210, 140, 'summary', C.px], [400, 150, 'moves the arm', C.line]], 236, 62);
  boxes(s, [[10, 160, 'student', C.rma, 'only its own past'], [210, 140, 'guess', C.rma, 'as close as it can']], 320, 62);
  arrow(s, 170, 267, 208, 267); arrow(s, 350, 267, 398, 267); arrow(s, 170, 351, 208, 351); arrow(s, 350, 351, 440, 300, C.rma);
  $('#fig-pointnet').append(s);
}
function figBoth() {
  const s = svg(560, 300, 'Shape and memory: the dots go through the shape reader, its summary and the arm, disk and path go into the memory, which moves the arm');
  boxes(s, [[10, 120, '64 dots', C.line, 'fresh every push'], [170, 120, 'shape reader', C.px, 'short summary']], 30, 60);
  boxes(s, [[10, 120, 'arm, disk, path', C.line]], 170, 60);
  boxes(s, [[330, 100, 'memory', C.mp, 'past + present'], [460, 90, 'moves', C.line]], 100, 60);
  arrow(s, 130, 60, 168, 60); arrow(s, 290, 60, 328, 120); arrow(s, 130, 200, 328, 140); arrow(s, 430, 130, 458, 130);
  add(s, 'path', { d: 'M 360 160 q 20 40 40 0', fill: 'none', stroke: C.mp, 'stroke-width': 2 });
  add(s, 'text', { x: 280, y: 270, 'font-size': 13, fill: C.muted, 'text-anchor': 'middle' }, 'all parts are trained together');
  $('#fig-both').append(s);
}
function figConfirm() {
  const s = svg(560, 360, 'Thirty-two fresh tools in three groups, and five tricks');
  add(s, 'text', { x: 10, y: 20, 'font-size': 14, class: 'm', fill: C.muted }, '32 fresh tools');
  boxes(s, [[10, 170, '16 new tools', C.line, 'familiar heads'], [195, 170, '8 new tools', C.line, 'hammers and hooks'], [380, 170, '8 forks', C.me, 'a new head type']], 34, 70);
  add(s, 'text', { x: 10, y: 150, 'font-size': 14, class: 'm', fill: C.muted }, 'five tricks, played while it pushes');
  ['wrong shape', 'memory wiped', 'blurry scan', 'crooked mount', 'seen from one side'].forEach((t, i) =>
    boxes(s, [[10 + (i % 3) * 185, 170, t, i < 2 ? C.me : C.line]], 165 + Math.floor(i / 3) * 80, 56));
  $('#fig-confirm').append(s);
}
function figTree() {
  const s = svg(560, 380, 'Success of memory alone with 200 tools: at most 4 pieces and a sideways reach up to 3.2 cm 91.7 percent; at most 4 pieces, reaching further 87.6; more pieces with the tip up to 8.2 cm off-centre 60.6; more pieces with the tip further off 40.0');
  const node = (x, y, t, c = C.line) => boxes(s, [[x - 98, 196, t, c]], y, 48);
  node(280, 20, 'at most 4 pieces?');
  node(140, 120, 'reaches up to 3.2 cm?'); node(420, 120, 'tip up to 8.2 cm off?');
  [[78, 'yes'], [196, 'no'], [358, 'yes'], [476, 'no']].forEach(([x, w]) => add(s, 'text', { x, y: 204, 'font-size': 12, class: 'm', fill: C.muted }, w));
  arrow(s, 240, 68, 160, 118); arrow(s, 320, 68, 400, 118);
  add(s, 'text', { x: 180, y: 96, 'font-size': 12, class: 'm', fill: C.muted }, 'yes'); add(s, 'text', { x: 370, y: 96, 'font-size': 12, class: 'm', fill: C.muted }, 'no');
  const leaf = (x, v, n) => {
    add(s, 'rect', { x: x - 60, y: 240, width: 120, height: 100, rx: 10, fill: '#111a24', stroke: v < 50 ? C.me : C.line, 'stroke-width': 2 });
    add(s, 'text', { x, y: 290, 'text-anchor': 'middle', 'font-size': 26, 'font-weight': 800, fill: v < 50 ? C.me : C.mp }, v.toFixed(0) + ' %');
    add(s, 'text', { x, y: 318, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, `${n} tools`);
  };
  leaf(70, 91.7, 26); leaf(210, 87.6, 38); leaf(350, 60.6, 93); leaf(490, 40.0, 43);
  arrow(s, 110, 168, 75, 238); arrow(s, 170, 168, 205, 238); arrow(s, 390, 168, 355, 238); arrow(s, 450, 168, 485, 238);
  add(s, 'text', { x: 280, y: 370, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'success of memory alone, average of the tools in each box');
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
    add(s, 'text', { x: 60, y: 245, 'font-size': 13, class: 'm', fill: C.muted }, 'shaded: where the disk may be · circles: the marks · solid: its trail');
    chart.append(s);
    $('#rule-take').textContent = ok ? `The disk strays ${err.toFixed(1)} cm at worst, not more than 2.5 cm: a success, if it also comes to rest at the end.`
      : `The disk strays ${err.toFixed(1)} cm at worst, more than 2.5 cm: a failure, even though it reaches the end.`;
    $('#rule-take').className = 'take' + (ok ? '' : ' warm');
    $('#xt-v').textContent = err.toFixed(1) + ' cm';
  }
  $('#xt').addEventListener('input', e => { err = +e.target.value; draw(); });
  pressGroup($('#rule-path'), d => { shape = d.path; draw(); });
  draw();
  // tools spread: real descriptors of the 16 training tools and the held-out/unseen test tools
  const s = svg(760, 320, 'Length against sideways reach of the 16 training tools and the 48 new tools');
  const X = v => 70 + v * 18, Y = v => 280 - v * 11;
  add(s, 'line', { x1: 70, x2: 740, y1: 280, y2: 280, stroke: C.line }); add(s, 'line', { x1: 70, x2: 70, y1: 20, y2: 280, stroke: C.line });
  [0, 10, 20, 30].forEach(v => add(s, 'text', { x: X(v), y: 300, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, v + ' cm'));
  [0, 10, 20].forEach(v => add(s, 'text', { x: 62, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v));
  add(s, 'text', { x: 400, y: 316, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'length');
  add(s, 'text', { x: 20, y: 150, 'font-size': 12, class: 'm', fill: C.muted, transform: 'rotate(-90 20 150)', 'text-anchor': 'middle' }, 'sideways reach (cm)');
  for (const t of geo.tools.filter(t => t.group === 'test' || t.group === 'training'))
    add(s, 'circle', { cx: X(t.length), cy: Y(t.lever), r: t.group === 'training' ? 6 : 4, fill: t.group === 'training' ? C.mp : '#5b6b80' });
  add(s, 'circle', { cx: 560, cy: 30, r: 6, fill: C.mp }); add(s, 'text', { x: 572, y: 35, 'font-size': 13 }, '16 training tools');
  add(s, 'circle', { cx: 560, cy: 52, r: 4, fill: '#5b6b80' }); add(s, 'text', { x: 572, y: 57, 'font-size': 13 }, '48 new tools');
  $('#tools-spread').append(s);
}
const picture = (id, t) => Object.assign($(id), { src: 'data:image/webp;base64,' + solids.pictures[t.seed], alt: t.label });
function demoThree() {
  pressGroup($('#three-sets'), d => {
    bars($('#three-chart'), [{ label: NAME.blind, value: D.first.blind[d.set], color: C.blind }, { label: NAME.me, value: D.first.memory[d.set], color: C.me }, { label: NAME.list, value: D.first.geometry[d.set], color: C.geo }]);
    $('#three-take').textContent = D.firstTakes[d.set];
  });
  buttons($('#three-tools'), D.firstTools.map(t => t.label), i => {
    const t = D.firstTools[i]; picture('#three-pic', t);
    bars($('#tool-chart'), [{ label: NAME.blind, value: t.v[0], color: C.blind }, { label: NAME.me, value: t.v[1], color: C.me }, { label: NAME.list, value: t.v[2], color: C.geo }], { dec: 0, w: 600, labelW: 140 });
    $('#tool-take').textContent = t.note;
  });
  const gap = () => {
    const on = $('#gap-switch').checked;
    bars($('#gap-chart'), [['memory', NAME.me, C.me], ['geometry', NAME.list, C.geo]].flatMap(([p, n, c]) => (on ? [0, 2] : [0]).map(k => ({
      label: `${n} · ${k ? 'hammers, hooks' : 'training tools'}`, value: D.first[p][k], color: k ? c : c + '77' }))), { labelW: 270 });
  };
  $('#gap-switch').addEventListener('change', gap); gap();
}
function demoPointNet() {
  const START = { A: [0.2, 0.9, 0.1], B: [0.7, 0.3, 0.5], C: [0.1, 0.2, 0.8], D: [0.9, 0.6, 0.3], E: [0.4, 0.1, 0.4] };
  let P = structuredClone(START), order = [...'ABCDE'];
  const feat = p => [p[0], p[1], 0.5 * (p[0] + p[2])];
  const summary = () => [0, 1, 2].map(j => Math.max(...order.map(n => feat(P[n])[j])));
  function draw(note) {
    const mx = summary(), el = $('#pn-chart'); el.replaceChildren();
    const s = svg(760, 250, 'The values of each dot and the largest of each column');
    ['value 1', 'value 2', 'value 3'].forEach((n, j) => add(s, 'text', { x: 170 + j * 150, y: 22, 'text-anchor': 'middle', 'font-size': 13, class: 'm', fill: C.muted }, n));
    order.forEach((name, i) => {
      add(s, 'text', { x: 30, y: 52 + i * 32, 'font-size': 14 }, `dot ${name}`);
      feat(P[name]).forEach((v, j) => {
        const win = Math.abs(v - mx[j]) < 1e-9;
        add(s, 'rect', { x: 110 + j * 150, y: 36 + i * 32, width: 120 * v, height: 22, rx: 3, fill: win ? C.px : '#2a3a4c' });
        add(s, 'text', { x: 116 + j * 150 + 120 * v, y: 52 + i * 32, 'font-size': 12, class: 'm', fill: win ? C.ink : C.muted }, v.toFixed(2));
      });
    });
    add(s, 'text', { x: 30, y: 228, 'font-size': 14, fill: C.mp }, 'summary');
    mx.forEach((v, j) => { add(s, 'rect', { x: 110 + j * 150, y: 212, width: 120 * v, height: 22, rx: 3, fill: C.mp }); add(s, 'text', { x: 116 + j * 150 + 120 * v, y: 228, 'font-size': 12, class: 'm' }, v.toFixed(2)); });
    el.append(s); $('#pn-take').textContent = note;
  }
  function shuffle() {
    const before = order.join('');
    do for (let i = 4; i > 0; i--) { const k = Math.floor(Math.random() * (i + 1)); [order[i], order[k]] = [order[k], order[i]]; } while (order.join('') === before);
    draw('The rows moved, the summary did not. The shape reader cannot tell two lists apart by their order.');
  }
  function move(name, to) {
    const a = summary(); P[name] = to; const b = summary(), n = b.filter((v, j) => Math.abs(v - a[j]) > 1e-9).length;
    draw(n ? `Dot ${name} moved and ${n === 1 ? 'one value' : n + ' values'} of the summary changed, because it had, or now has, the largest value of a column.` : `Dot ${name} moved, but it has no largest value, before or after. The summary stays the same.`);
  }
  const reset = () => { P = structuredClone(START); order = [...'ABCDE']; };
  $('#pn-shuffle').addEventListener('click', shuffle);
  $('#pn-move').addEventListener('click', () => move('ABCDE'[Math.floor(Math.random() * 5)], [Math.random(), Math.random(), Math.random()]));
  $('#pn-chart').addEventListener('case', e => { reset(); ({ order: shuffle, matters: () => move('D', [0.5, 0.4, 0.2]), ignored: () => move('E', [0.3, 0.2, 0.2]) })[e.detail](); });
  draw('The shape reader keeps the largest value of each column (blue). The bottom row is its summary of the shape.');
  pressGroup($('#pn-sets'), d => {
    bars($('#pn-res'), [{ label: NAME.list, value: D.first.geometry[d.set], color: C.geo }, { label: 'first shape reader', value: D.reader.pointnet[d.set], color: C.px }, { label: NAME.me, value: D.first.memory[d.set], color: C.me },
      { label: 'shape guesser, long memory', value: D.reader.rma[d.set], color: C.rma }, { label: 'shape guesser, last second only', value: D.reader.rma_tcn[d.set], color: C.rma }], { labelW: 250 });
    $('#pn-res-take').textContent = D.readerTakes[d.set];
  });
}
function demoAblate() {
  const steps = ['fresh dots for every push', 'shape reader', 'directions of the surface', '128 dots instead of 64'];
  const host = $('#abl-switches'); let k = 0; // the changes were tested one after the other: the first k are on
  steps.forEach((t, i) => {
    const l = document.createElement('label'); l.className = 'switch';
    l.innerHTML = `<input type="checkbox"> ${t}`; host.append(l);
    l.firstChild.addEventListener('change', e => { k = e.target.checked ? i + 1 : i; draw(); });
  });
  function draw() {
    $$('input', host).forEach((inp, i) => (inp.disabled = i !== k && i !== k - 1)); // the next one on, or the last one off
    const a = D.ablation[k];
    bars($('#abl-chart'), [{ label: 'familiar heads', value: a.v[1], color: C.px }, { label: 'hammers and hooks', value: a.v[2], color: C.px }, { label: 'training tools', value: a.v[0], color: '#2c5b8f' }]);
    $('#abl-take').textContent = `${a.name}: ${a.note}`;
  }
  draw();
  pressGroup($('#abl-set'), d => {
    bars($('#abl-eff'), D.ablationEffects.map(e => ({
      label: e.label, value: e[d.set][0], color: e[d.set][1] > 0 || e[d.set][2] < 0 ? (e[d.set][0] > 0 ? C.mp : C.me) : C.grey, text: ci(e[d.set]) })), { domain: [-48, 34], unit: '', labelW: 230 });
    $('#abl-eff-take').textContent = D.ablationTakes[d.set];
  });
}
function demoBoth() {
  pressGroup($('#both-sets'), d => {
    bars($('#both-chart'), [{ label: NAME.mp, value: D.both.mp[d.set], color: C.mp }, { label: NAME.px, value: D.both.px[d.set], color: C.px }, { label: NAME.me, value: D.first.memory[d.set], color: C.me }]);
    $('#both-take').textContent = D.bothTakes[d.set];
  });
  buttons($('#both-tools'), D.bothTools.map(t => t.label), i => {
    const t = D.bothTools[i]; picture('#both-pic', t);
    bars($('#both-tool-chart'), [{ label: NAME.mp, value: t.v[0], color: C.mp }, { label: NAME.me, value: t.v[1], color: C.me }, { label: NAME.px, value: t.v[2], color: C.px }], { dec: 0, w: 600, labelW: 140 });
    $('#both-tool-take').textContent = t.note;
  });
  bars($('#rma-chart'), [
    { label: 'memory alone', value: 54.3, color: C.me },
    { label: 'shape guesser, long memory', value: 44.7, color: C.rma },
    { label: 'shape guesser, last second only', value: 44.7, color: C.rma },
    { label: 'their teacher: shape alone', value: 51.8, color: C.px }], { labelW: 250 });
}
function board() {
  const cols = ['robot', 'training tools', 'familiar heads', 'hammers and hooks'], tb = $('#board');
  let sortK = 2;
  function draw() {
    const rows = [...D.board].sort((a, b) => sortK === 0 ? a[0].localeCompare(b[0]) : b[sortK] - a[sortK]);
    tb.innerHTML = '<tr>' + cols.map((c, i) => `<th ${i === sortK ? `aria-sort="${i ? 'descending' : 'ascending'}"` : ''}>${c}${i === sortK ? (i ? ' ↓' : ' ↑') : ''}</th>`).join('') + '</tr>' +
      rows.map(r => `<tr class="${r[0] === NAME.mp ? 'hi' : ''}"><td>${r[0]}</td>${r.slice(1).map(v => `<td>${v.toFixed(1)} %</td>`).join('')}</tr>`).join('');
    $$('th', tb).forEach((th, i) => th.addEventListener('click', () => { sortK = i; draw(); }));
  }
  draw();
}
function demoConfirm() {
  buttons($('#conf-sets'), D.confirm.map(c => c.label), i => {
    const c = D.confirm[i];
    bars($('#conf-chart'), [{ label: NAME.mp, value: c.v[2], color: C.mp }, { label: NAME.px, value: c.v[1], color: C.px }, { label: NAME.me, value: c.v[0], color: C.me }]);
  });
  let pol = 'mp', probe = 0;
  const probes = D.probes4;
  const pick = buttons($('#probe-sw'), probes.map(p => p.label), i => { probe = i; draw(); }, { cls: 'warm' });
  function draw() {
    const p = probes[probe], v = p[pol], n = probes[0][pol];
    $$('#probe-sw button').forEach((b, i) => (b.disabled = !probes[i][pol])); // shape alone has no memory to wipe
    if (!v) { pick(0); return; }
    bars($('#probe-chart'), [
      { label: 'familiar heads · normal', value: n[0], color: '#2a5a63' }, { label: 'familiar heads · tricked', value: v[0], color: C[pol] },
      { label: 'hammers, hooks · normal', value: n[1], color: '#2a5a63' }, { label: 'hammers, hooks · tricked', value: v[1], color: C[pol] }]);
    $('#probe-take').textContent = p.note;
  }
  pressGroup($('#probe-pol'), d => { pol = d.p; draw(); });
  buttons($('#fail-sets'), D.fail.map(f => f.label), i => {
    const f = D.fail[i];
    bars($('#fail-chart'), D.failCols.map((c, j) => ({ label: c, value: f.v[j], color: j === 0 ? C.mp : j < 3 ? C.geo : C.me })), { labelW: 250, domain: [0, 100] });
    $('#fail-take').textContent = f.note;
  });
  pick(0);
}
const BANKS = ['16', '64', '256', '1,024'];
function demoScale() {
  let last = 0; // where the slider stood before the switch
  const draw = () => {
    const str = $('#stretch').checked, b = str ? 2 : +$('#bank').value, key = str ? 'stretch' : ['t16', 't64', 't256', 't1024'][b];
    $('#bank').value = b; $('#bank-v').textContent = str ? '256, half of them bigger' : BANKS[b];
    const v = D.bank[key], d = v[0] - D.bank.t16[0];
    bars($('#bank-chart'), D.bankCols.map((c, j) => ({ label: c, value: v[j], color: j === 6 ? C.me : j === 7 ? '#2c5b8f' : C.mp })), { labelW: 230, rowH: 35 });
    $('#bank-take').textContent = key === 't16' ? 'The starting point: 16 training tools.' : key === 'stretch'
      ? `${fmt(d, 0)} points better than with 16 tools. With the oversized tools it is 15 points ahead of the ordinary 256.` : `${fmt(d, 0)} points better than with 16 tools, over all 48 new tools.`;
  };
  $('#bank').addEventListener('input', () => { $('#stretch').checked = false; last = +$('#bank').value; draw(); });
  $('#stretch').addEventListener('change', () => { if (!$('#stretch').checked) $('#bank').value = last; draw(); }); draw();
  const rank = () => {
    const on = $('#rank-sw').checked, k = on ? 1 : 0;
    bars($('#rank-chart'), ['mp', 'px', 'me'].map(p => ({ label: NAME[p], value: D.rank[p][k], color: C[p] })));
    $('#rank-take').textContent = on ? 'With 256 tools, shape alone (75.8 %) is level with shape + memory (76.0 %). The lead of 18 points is gone. Memory alone trails by 15.'
      : 'With 16 tools, shape + memory is about 18 points ahead of both others.';
  };
  $('#rank-sw').addEventListener('change', rank); rank();
  bars($('#scale-wait'), [
    { label: 'shape + memory, 16 tools', value: 88.1, color: '#2a5a63' }, { label: 'shape + memory, 256 tools', value: 86.0, color: C.mp },
    { label: 'memory alone, 16 tools', value: 71.7, color: '#7a3a22' }, { label: 'memory alone, 256 tools', value: 64.1, color: C.me }], { labelW: 230 });
  // coverage toggles on the theory slide
  const groups = new Set(['training', 'stretch', 'test']);
  const sec = $('#t-scale'), host = $('#cov-toggles');
  [['training', 'first 16', '#3fd0e0'], ['bank64', 'up to 64', '#3987e5'], ['bank256', 'up to 256', '#5b6b80'], ['stretch', '128 bigger ones', '#eb6834'], ['test', '48 new test tools', '#e6edf3']].forEach(([g, t, c]) => {
    const b = Object.assign(document.createElement('button'), { className: 'btn leg' });
    b.innerHTML = `<span style="color:${c}">●</span> ${t}`;
    b.setAttribute('aria-pressed', groups.has(g));
    b.addEventListener('click', () => { groups.has(g) ? groups.delete(g) : groups.add(g); b.setAttribute('aria-pressed', groups.has(g)); sec.dispatchEvent(new CustomEvent('groups', { detail: groups })); });
    host.append(b);
  });
  const fire = () => sec.dispatchEvent(new CustomEvent('groups', { detail: groups }));
  sec.addEventListener('tabchange', fire); new MutationObserver(fire).observe(sec, { attributes: true, attributeFilter: ['class'] });
}
const WIN = ['0.02 s', '0.1 s', '0.2 s', '0.5 s', '1 s', '2 s', '10 s, the whole push'];
function demoUse() {
  let set = 'held';
  const draw = () => {
    const i = +$('#win').value, k = set === 'held' ? 0 : 1;
    $('#win-v').textContent = WIN[i];
    const mp = D.window.mp.normal[k] + (i < 6 ? D.window.mp.change[i][k] : 0);
    const me = D.window.me.normal[k] + (i < 6 ? D.window.me.change[i][k] : 0);
    bars($('#win-chart'), [{ label: NAME.mp, value: mp, color: C.mp }, { label: NAME.me, value: me, color: C.me }], { w: 520, labelW: 140 });
    const tl = $('#win-time'); tl.replaceChildren();
    const s = svg(520, 54, 'How much it remembers of a push of 10 seconds');
    const secs = [0.02, 0.1, 0.2, 0.5, 1, 2, 10][i];
    add(s, 'rect', { x: 10, y: 14, width: 500, height: 18, rx: 4, fill: '#16212d' });
    add(s, 'rect', { x: 10, y: 14, width: Math.max(3, 500 * secs / 10), height: 18, rx: 4, fill: C.mp });
    add(s, 'text', { x: 10, y: 50, 'font-size': 12, class: 'm', fill: C.muted }, 'what it remembers of a push that lasts 10 seconds');
    tl.append(s);
    $('#win-take').textContent = i === 6 ? 'The normal case: nothing is wiped during the push.' :
      `Shape + memory loses ${fmt(-D.window.mp.change[i][k], 0)} points, memory alone ${fmt(-D.window.me.change[i][k], 0)}. ` + (i >= 3 ? 'Whoever knows the shape gets by with half a second.' : 'Such a short memory hurts both.');
  };
  $('#win').addEventListener('input', draw);
  pressGroup($('#win-set'), d => { set = d.set; draw(); });
  const sec = $('#d-use');
  let reg = 0, rset = 'held';
  const regDraw = () => {
    const r = D.regions[reg], k = rset === 'held' ? 0 : 1;
    bars($('#reg-chart'), [{ label: NAME.px, value: r.px[k], color: C.px }, { label: NAME.mp, value: r.mp[k], color: C.mp }], { domain: [-60, 18], unit: 'points', w: 520, labelW: 140 });
    $('#reg-take').textContent = r.note; sec.dispatchEvent(new CustomEvent('region', { detail: r.key }));
  };
  buttons($('#reg-btn'), D.regions.map(r => r.label), i => { reg = i; regDraw(); });
  pressGroup($('#reg-set'), d => { rset = d.set; regDraw(); });
  sec.addEventListener('tabchange', e => { if (e.detail === 1) regDraw(); });
  const crit = () => {
    const tr = $('#crit-sw').checked, src = tr ? D.crit.trained : D.crit.untrained;
    bars($('#crit-chart'), ['head', 'support', 'tip'].map(r => ({ label: r === 'tip' ? 'last 2 cm' : r, value: src[r], color: r === 'head' ? C.me : r === 'support' ? C.mp : C.ink, text: `${src[r].toFixed(2)} ×` })), { domain: [0, 2.6], unit: '', w: 520, labelW: 90 });
    $('#crit-take').textContent = tr ? 'After training the support counts almost twice as much as its size suggests, the head less.' : 'Before training the tip stands out, the head counts about as much as its size suggests.';
  };
  $('#crit-sw').addEventListener('change', crit); crit();
  // theory slide region buttons
  const tsec = $('#t-use');
  buttons($('#use-regions'), D.regions.map(r => r.label), i => tsec.dispatchEvent(new CustomEvent('region', { detail: D.regions[i].key })));
}
const FEATURE = { length: 'length', tip: 'tip position', lever: 'sideways reach' };
const PNAME = { px: NAME.px, mp: NAME.mp, me: NAME.me }, cap = s => s[0].toUpperCase() + s.slice(1);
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
    bars($('#design-chart'), ['px', 'mp', 'me'].map(p => ({ label: PNAME[p], value: v[p], color: C[p] })), { w: 560, labelW: 140 });
    const span = a => { const x = near.map(({ t }) => t[a]); return `${Math.min(...x)}–${Math.max(...x)} cm`; };
    const far = near.reduce((s, n) => s + n.d, 0) / near.length > 1;
    $('#design-take').textContent = far ? 'No tool like this among the 200: the bars come from tools that differ clearly, so do not read much into them.'
      : v[first] - v[second] < 5 ? `${cap(PNAME[first])} is highest, ${PNAME[second]} less than 5 points behind.` : `${cap(PNAME[first])} leads by ${fmt(v[first] - v[second], 0)} points.`;
    $('#design-take').classList.toggle('warm', far);
    $('#design-note').textContent = `Each bar is the average success with the ${near.length} most similar of the 200 tools: length ${span('length')}, sideways reach ${span('lever')}, tip off-centre ${span('tip')}. The sketch only illustrates your settings.`;
    const el = $('#tool-sketch'); el.replaceChildren();
    const s = svg(260, 300, `Sketch of a tool ${len} cm long reaching ${lev} cm sideways, its tip ${tip} cm off-centre; illustrative`);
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
  const NAMES = { support: 'support', length: 'length', lever: 'sideways reach', tip: 'tip off-centre', width: 'width of the tip', mass: 'weight' };
  const low = (r, a, b) => (r[`${a}-${b}`] ? r[`${a}-${b}`][1] : -r[`${b}-${a}`][2]); // lower end of the interval of a minus b
  const range = name => {
    const el = $('#range-chart'); el.replaceChildren();
    const rows = T200.ranges[name], gw = 840 / rows.length, bw = 34, Y = v => 240 - v * 2.1;
    const s = svg(880, 306, `Success of the three robots by ${NAMES[name]}`);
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
    const s = svg(880, 330, 'Success per head type for the chosen robots'), gw = 840 / heads.length, bw = Math.min(18, (gw - 10) / pol.length);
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
  ['px', 'mp', 'me'].map(p => [p, NAME[p]]).forEach(([p, t]) => {
    const b = Object.assign(document.createElement('button'), { className: 'btn leg' }); b.setAttribute('aria-pressed', true);
    b.innerHTML = `<span style="color:${C[p]}">●</span> ${t}`;
    b.addEventListener('click', () => {
      shown.has(p) ? shown.delete(p) : shown.add(p); b.setAttribute('aria-pressed', shown.has(p)); hd();
      $$('#head-pol button').forEach(x => (x.disabled = shown.size === 1 && x.getAttribute('aria-pressed') === 'true')); // one robot always stays
    });
    $('#head-pol').append(b);
  });
  hd();
  let desc = 'length';
  const T = [0, 0.2, 0.6, 1, 2, 4, 9.8];
  const hs = () => {
    const i = +$('#hs').value; $('#hs-v').textContent = T[i] + ' s';
    const H = D.hidden[desc];
    const row = (label, v, color) => ({ label, value: Math.max(0, v), color, text: v.toFixed(2) });
    bars($('#hs-chart'), [row('memory alone · what it remembers', H.me[i][0], C.me), row('memory alone · what it sees right now', H.me[i][1], '#7a3a22'),
      row('shape + memory · what it remembers', H.mp[i][0], C.mp), row('shape + memory · what it sees right now', H.mp[i][1], '#2a5a63')], { domain: [0, 1], labelW: 280 });
    const d = H.me[i][0] - H.me[i][1];
    $('#hs-take').textContent = `How well the ${FEATURE[desc]} can be told ${T[i]} s after the start (1 = perfectly, 0 = a guess). ` +
      (Math.abs(d) < 0.06 ? 'What memory alone remembers says about as much as what it sees right now.' : d > 0 ? 'Here the memory holds clearly more than the moment.' : 'Here the moment says more than the memory.');
  };
  $('#hs').addEventListener('input', hs);
  pressGroup($('#hs-desc'), d => { desc = d.d; hs(); });
}
function checkB() {
  const draw = () => {
    const on = $('#cb-sw').checked, k = on ? 1 : 0;
    $('#cb-table').innerHTML = `<tr><th>push with</th><th>${NAME.mp}</th><th>${NAME.px}</th><th>${NAME.me}</th></tr>` +
      D.bankCols.map((c, j) => {
        const v = ['mp', 'px', 'me'].map(p => D.cb[p][k][j]), best = Math.max(...v);
        return `<tr><td>${c}</td>${v.map(x => `<td style="color:${x === best ? 'var(--accent)' : 'inherit'}">${x.toFixed(1)} %</td>`).join('')}</tr>`;
      }).join('');
  };
  $('#cb-sw').addEventListener('change', draw); draw();
}
function recap() {
  $('#chain').innerHTML = D.chain.map(([n, a, b]) => `<li><span class="tag">${n}</span><div>${a}<small>next question: ${b}</small></div></li>`).join('');
}

/* ================= steps 08-11 ================= */
const BEST = '#9b7bff';
const POL = [['mp', NAME.mp, C.mp], ['px', NAME.px, C.px], ['me', NAME.me, C.me], ['final', NAME.final, BEST]];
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
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || (e.key === ' ' && tabbed)) { e.preventDefault(); show(i); } });
  });
  el.append(s); show(P.length - 1);
}
function figPosture() {
  const s = svg(560, 380, 'Side view of three starts: the standard start, the same start moved up, and the same start moved back; illustrative');
  [['its own start', 0, 0, C.mp], ['moved up', 0, -70, C.me], ['moved back', -55, 0, C.geo]].forEach(([t, dx, dy, c], i) => {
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
  const s = svg(560, 390, 'The robot sees arm, disk, path and the dots of the tool. Only in practice, a coach also sees the exact error, the path ahead and the size of the tool. The rule tightens from 3.5 to 2.5 cm');
  add(s, 'text', { x: 10, y: 22, 'font-size': 14, class: 'm', fill: C.mp }, 'the robot (in practice and later)');
  boxes(s, [[10, 200, 'arm, disk, path + 64 dots', C.line], [250, 150, 'shape + memory', C.mp], [450, 100, 'moves', C.line]], 34, 58);
  arrow(s, 210, 63, 248, 63); arrow(s, 400, 63, 448, 63);
  add(s, 'text', { x: 10, y: 128, 'font-size': 14, class: 'm', fill: BEST }, 'the coach (in practice only)');
  boxes(s, [[10, 200, 'the same, plus', C.line, 'error, path ahead, tool size'], [250, 150, 'coach', BEST], [450, 100, 'how good?', C.line]], 140, 66);
  arrow(s, 210, 173, 248, 173); arrow(s, 400, 173, 448, 173);
  add(s, 'text', { x: 10, y: 248, 'font-size': 14, class: 'm', fill: C.rma }, 'the tightening rule: how far the disk may stray');
  ['3.5', '3.25', '3.0', '2.75', '2.5'].forEach((t, i) => {
    add(s, 'rect', { x: 10 + i * 110, y: 264 + i * 12, width: 100, height: 92 - i * 12, rx: 6, fill: '#111a24', stroke: i === 4 ? C.rma : C.line, 'stroke-width': 2 });
    add(s, 'text', { x: 60 + i * 110, y: 342, 'text-anchor': 'middle', 'font-size': 16 }, t + ' cm');
  });
  add(s, 'text', { x: 500, y: 378, 'text-anchor': 'middle', 'font-size': 12, fill: C.muted }, 'the real rule');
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
      { label: n + ' · own start', value: V[k][0], color: c }, { label: n + ' · same start', value: V[k][1], color: c + '88' }]), { labelW: 260, rowH: 34 });
    $('#post-take').textContent = V.note;
  });
  let dir = 'raise';
  const draw = () => {
    const i = +$('#off').value, V = D.offsets[dir]; $('#off-v').textContent = [3, 6, 9][i] + ' cm';
    bars($('#off-chart'), POL.slice(0, 3).map(([k, n, c]) => ({ label: n, value: V[k][i][0], color: c, text: ci(V[k][i]) })), { domain: [-70, 8], w: 860, labelW: 190 });
    $('#off-take').textContent = {
      raise: ['3 cm up costs the two robots that know the shape nothing measurable. Memory alone loses 22 points, but its three training runs disagree widely.',
        '6 cm up costs every robot something, memory alone by far the most.', '9 cm up is hard for every robot, even for the one that is told the shape.'],
      back: ['3 cm back costs almost nothing.', '6 cm back costs the two robots that know the shape 4–5 points, and memory alone 10.',
        '9 cm back costs 10–16 points, less than 9 cm up for every robot.'],
    }[dir][i];
  };
  $('#off').addEventListener('input', draw); pressGroup($('#off-dir'), d => { dir = d.d; draw(); });
  let desc = 'length'; const T = [0, 0.6, 1, 2, 4, 9.8], own = [0, 2, 3, 4, 5, 6];
  const sh = () => {
    const i = +$('#sh').value; $('#sh-v').textContent = T[i] + ' s';
    const a = D.hidden[desc].me[own[i]][0], b = D.hiddenShared[desc][i];
    bars($('#sh-chart'), [{ label: 'each tool its own start', value: Math.max(0, a), color: C.me, text: a.toFixed(2) },
      { label: 'the same start for all', value: Math.max(0, b), color: '#b9532a', text: Math.max(0, b).toFixed(2) }], { domain: [0, 1], labelW: 200 });
    $('#sh-take').textContent = `How well the ${FEATURE[desc]} can be told from what memory alone remembers, ${T[i]} s after the start. With the same start for all `
      + (b < 0.1 ? 'it does not know it yet.' : b < 0.5 ? 'pushing has revealed only some of it.' : 'pushing has revealed most of it.');
  };
  $('#sh').addEventListener('input', sh); pressGroup($('#sh-desc'), d => { desc = d.d; sh(); });
}
function demoTrain() {
  const draw = () => {
    const pc = $('#tr-pc').checked, tc = $('#tr-tc').checked, k = pc && tc ? 'both' : pc ? 'critic' : tc ? 'curriculum' : 'base', v = D.train[k];
    bars($('#tr-chart'), D.bankCols.map((c, j) => ({ label: c, value: v[j], color: j === 7 ? '#2c5b8f' : k === 'base' ? C.mp : BEST })), { labelW: 230, rowH: 35 });
    $('#tr-take').textContent = { base: 'The starting point: shape + memory, trained with 256 tools of which half are bigger: 82.1 %.', critic: 'Only the better-informed coach: 86.2 % with all 48 new tools, 4.1 points more.',
      curriculum: 'Only the rule that tightens: 87.0 %, 4.9 points more.', both: 'Both together: 89.4 %, 7.3 points more. This is our final robot.' }[k];
  };
  $('#tr-pc').addEventListener('change', draw); $('#tr-tc').addEventListener('change', draw); draw();
  pressGroup($('#tr-ci'), d => {
    bars($('#tr-ci-chart'), D.trainCI.map(r => ({ label: r.label, value: r.d, color: r[d.k][0] > 0 ? BEST : C.grey, text: ci([r.d, ...r[d.k]]) })), { domain: [0, 14], w: 860, labelW: 210 });
    $('#tr-ci-take').textContent = d.k === 'seeds' ? 'In the test we had planned, all three help: no range reaches zero.'
      : 'If the 48 tools could have been others as well, only both changes together stay clear of zero. Each change alone is a likely gain, not a certain one.';
  });
  const fail = () => {
    const on = $('#tr-fail-sw').checked;
    bars($('#tr-fail'), D.trainFail.map(([l, a, b]) => ({ label: l, value: on ? b : a, color: on ? BEST : C.mp })), { domain: [0, 8], labelW: 260 });
  };
  $('#tr-fail-sw').addEventListener('change', fail); fail();
  const L = [3.5, 3.25, 3, 2.75, 2.5]; let lv = 0;
  const cur = () => {
    const el = $('#cur-chart'), s = svg(760, 190, `Level ${lv} of 4: the disk may stray ${L[lv]} cm`);
    add(s, 'rect', { x: 20, y: 80 - L[lv] * 18, width: 480, height: L[lv] * 36, rx: 8, fill: '#16313a' });
    add(s, 'rect', { x: 20, y: 35, width: 480, height: 90, rx: 8, fill: 'none', stroke: C.rma, 'stroke-width': 2, 'stroke-dasharray': '6 5' });
    add(s, 'line', { x1: 20, x2: 500, y1: 80, y2: 80, stroke: C.mp, 'stroke-width': 2 });
    add(s, 'text', { x: 530, y: 74, 'font-size': 30, 'font-weight': 800, fill: C.mp }, `± ${L[lv]} cm`);
    add(s, 'text', { x: 530, y: 100, 'font-size': 14, fill: C.muted }, `level ${lv} of 4`);
    add(s, 'text', { x: 20, y: 176, 'font-size': 12, class: 'm', fill: C.muted }, 'shaded: where the disk may be in this practice world · dashed: the real rule, 2.5 cm');
    el.replaceChildren(s); $('#cur-ok').disabled = lv === 4; $('#cur-bad').disabled = lv === 0;
    $('#cur-take').textContent = lv === 4 ? 'It now practises at the real rule. A failure would loosen the limit again.' : `If the disk strays more than ${L[lv]} cm, this practice push ends. ${lv ? 'One more success makes the limit stricter, a failure looser.' : 'This is the loosest limit. A success makes it stricter.'}`;
  };
  $('#cur-ok').addEventListener('click', () => { lv = Math.min(4, lv + 1); cur(); });
  $('#cur-bad').addEventListener('click', () => { lv = Math.max(0, lv - 1); cur(); });
  $('#cur-chart').addEventListener('level', e => { lv = e.detail; cur(); }); cur();
}
function demoObjects() {
  const O = D.objects;
  buttons($('#obj-btn'), O.map(o => o.label), i => {
    const o = O[i], s = svg(260, 220, `${o.label} from above, with the training disk dashed`);
    footprint(s, o, 130, 100, 20, { fill: '#24384a', stroke: C.mp, 'stroke-width': 2 });
    footprint(s, { r: 3 }, 130, 100, 20, { fill: 'none', stroke: C.me, 'stroke-width': 2, 'stroke-dasharray': '5 5' });
    add(s, 'text', { x: 130, y: 212, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'dashed: the training disk');
    $('#obj-sketch').replaceChildren(s);
    bars($('#obj-chart'), POL.map(([, n, c], k) => ({ label: n, value: o.v[k], color: c })), { domain: [-46, 16], unit: 'points', w: 620, labelW: 140 });
    $('#obj-take').textContent = o.note;
  });
  const s = svg(880, 60 + O.length * 36, 'Change in success per object and robot');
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
const ARM = { 'v10 best': [NAME.final, BEST], stretched: ['before better practice', C.mp], pointnet64_xyz: [NAME.px, C.px], memory: [NAME.me, C.me] }; // keys as in novel_results.json
const GROUP = { Control: 'ordinary', 'New heads': 'new heads', 'New structure': 'new structure', 'Everyday tools': 'everyday tools', 'all 40 new tools': 'all 40 unusual ones' };
function demoNovel() {
  const sec = $('#d-novel'), grid = $('#nov-grid'), info = $('#nov-info');
  const picture = t => Object.assign(new Image(), { src: 'data:image/webp;base64,' + t.img, alt: t.name });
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
    if (t.group !== last) grid.append(Object.assign(document.createElement('p'), { className: 'lab', textContent: GROUP[(last = t.group)] }));
    const b = Object.assign(document.createElement('button'), { title: t.name });
    b.append(picture(t)); b.addEventListener('click', () => pick(i)); grid.append(b); return b;
  });
  function pick(i) {
    const t = novel[i], c = Object.assign(document.createElement('div'), { className: 'chart' });
    btns.forEach((b, j) => b.setAttribute('aria-pressed', i === j));
    sec.dispatchEvent(new CustomEvent('tool', { detail: i }));
    info.replaceChildren(Object.assign(document.createElement('h3'), { textContent: cap(t.name) + (t.group === 'Control' ? ', an ordinary tool' : '') }), c);
    bars(c, Object.entries(ARM).map(([a, [n, color]]) => ({ label: n, value: 100 * R.per_tool[t.seed][a], color })), { w: 520, labelW: 160, rowH: 28, dec: 0 });
  }
  pick(0);
  const pct = d => [d.difference, d.low, d.high].map(x => 100 * x);
  buttons($('#nov-pol'), Object.values(ARM).map(a => a[0]), i => {
    const [a, [n, color]] = Object.entries(ARM)[i];
    bars($('#nov-group'), Object.entries(R.success[a]).map(([g, v]) => ({ label: GROUP[g], value: 100 * v.mean, color: g === 'Control' ? C.grey : color })), { w: 520, labelW: 140 });
    $('#nov-group-take').textContent = `${cap(n)}, compared with the ordinary tools, in points. `
      + Object.entries(R.drop[a]).map(([g, d]) => `${cap(GROUP[g])}: ${ci(pct(d))}, ${d.high < 0 ? 'clearly harder' : 'may be chance'}`).join('. ') + '.';
  });
  const G = Object.entries(R.comparison), planned = G.find(([k]) => k.startsWith('all'))[1];
  bars($('#nov-gain'), G.map(([k, v]) => ({ label: GROUP[k], value: 100 * v.seeds.difference, color: v.seeds.excludes_zero ? BEST : C.grey, text: ci(pct(v.seeds)) })), { domain: [-15, 35], w: 640, labelW: 140 });
  $('#nov-gain-take').textContent = (planned.seeds.low > 0 ? 'The better practice of step 09 also pays off with unusual tools' : 'It is not certain that the better practice of step 09 pays off with unusual tools')
    + (planned.seeds_and_tools.low > 0 ? ', and not only with the ones we happened to pick.' : ', and it may depend on the tools we picked.')
    + ' Shown: the final robot minus the same robot before that practice, in points, with the likely range.';
  const s = svg(560, 330, 'Success of the final robot against the strangeness of each tool'), mx = Math.max(...novel.map(t => t.distance)) * 1.05;
  const X = v => 50 + v / mx * 490, Y = v => 270 - v * 250, GC = { Control: C.grey, 'New heads': C.geo, 'New structure': C.me, 'Everyday tools': C.rma };
  [0, 0.5, 1].forEach(v => {
    add(s, 'line', { x1: 50, x2: 550, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line });
    add(s, 'text', { x: 44, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, 100 * v + ' %');
  });
  novel.forEach(t => {
    const v = R.per_tool[t.seed]['v10 best'], c = add(s, 'circle', { cx: X(t.distance), cy: Y(v), r: 6, fill: GC[t.group], stroke: '#0b1016' });
    add(c, 'title', {}, `${t.name}: ${(100 * v).toFixed(0)} %`);
  });
  Object.entries(GC).forEach(([k, c], i) => {
    add(s, 'circle', { cx: 60 + i * 130, cy: 316, r: 5, fill: c }); add(s, 'text', { x: 70 + i * 130, y: 320, 'font-size': 12 }, GROUP[k]);
  });
  add(s, 'text', { x: 550, y: 290, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, 'stranger →');
  $('#nov-dist').append(s);
  const r = R.novelty['v10 best'];
  $('#nov-dist-take').textContent = `Final robot, one dot per tool. The dots do not fall towards the right: strange tools are not harder on the whole (correlation ${fmt(r.rho, 2)}, as good as none).`;
}
/** Sets a control as if the user had: slider, switch, n-th button, list of on/off buttons, or a figure's own case. */
function operate([sel, v]) {
  const e = $(sel), fire = (el, type) => el.dispatchEvent(new Event(type, { bubbles: true }));
  if (typeof v === 'object' && !Array.isArray(v)) { const [type, detail] = Object.entries(v)[0]; e.dispatchEvent(new CustomEvent(type, { detail })); return; }
  if (e.matches('input[type=range]')) { e.value = v; fire(e, 'input'); return; }
  if (e.matches('input')) { if (e.checked !== v) { e.checked = v; fire(e, 'change'); } return; }
  const all = $$('button,[role=button],th,input', e), press = b => b.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
  if (!Array.isArray(v)) { press(all[v]); return; }
  const on = b => (b.matches('input') ? b.checked : b.getAttribute('aria-pressed') === 'true');
  all.forEach((b, i) => { if (v.includes(i) && !on(b)) press(b); }); // on first, a group may not be empty; then off from the last, as a chain allows
  for (let i = all.length; i--;) if (!v.includes(i) && on(all[i])) press(all[i]);
}
/** Builds the "What you can change" / "Show this" box of every slide that can be operated. */
function guides() {
  for (const [key, g] of Object.entries(GUIDE)) {
    const [id, tab] = key.split('/'), sec = $('#' + id), panel = tab === undefined ? $('.panel', sec) : $$('[role=tabpanel]', sec)[tab], stage = $('.stage', sec);
    const box = Object.assign(document.createElement('aside'), { className: 'guide', innerHTML: `<h4>What you can change</h4><ul>${g.how.map(([a, b]) => `<li><b>${a}</b> ${b}</li>`).join('')}</ul>` });
    if (g.cases) {
      const row = Object.assign(document.createElement('div'), { className: 'try' }), say = Object.assign(document.createElement('p'), { className: 'say' });
      say.setAttribute('aria-live', 'polite');
      const bs = g.cases.map(c => {
        const b = Object.assign(document.createElement('button'), { className: 'btn', textContent: c.t }); b.setAttribute('aria-pressed', false);
        b.addEventListener('click', () => { c.set.forEach(operate); bs.forEach(x => x.setAttribute('aria-pressed', x === b)); say.textContent = c.say; });
        row.append(b); return b;
      });
      const free = e => { if (e.isTrusted && !box.contains(e.target)) { bs.forEach(x => x.setAttribute('aria-pressed', false)); say.textContent = ''; } }; // the user took over
      for (const ev of ['input', 'click']) (panel ?? $('.copy', sec)).addEventListener(ev, free);
      box.append(Object.assign(document.createElement('h4'), { textContent: 'Show this' }), row, say);
    }
    if (panel && stage) { // under the 3D picture, one per tab
      let side = $('.side', sec);
      if (!side) { side = Object.assign(document.createElement('div'), { className: 'side' }); stage.before(side); side.append(stage); }
      side.append(box); box.hidden = tab !== '0'; sec.addEventListener('tabchange', e => (box.hidden = e.detail !== +tab));
    } else if (panel) { // beside the chart
      const main = Object.assign(document.createElement('div'), { className: 'main' }); main.append(...panel.childNodes); panel.append(main, box); panel.classList.add('guided');
    } else $('.copy', sec).append(box);
  }
}
function cast() {
  $('#cast').innerHTML = [[C.me, NAME.me, 'feels the tool out while pushing'], [C.px, NAME.px, 'is told the shape'], [C.mp, NAME.mp, 'both'], [BEST, NAME.final, 'both, after the best practice']]
    .map(([c, n, t]) => `<span style="color:${c}">●</span> <b>${n}</b>: ${t}`).join('<br>');
  $('#terms').innerHTML = '<tr><th>in this lecture</th><th>technically</th></tr>' + D.terms.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join('');
}
/** Videos play only while their section is on screen. */
function playVideos(sec) {
  for (const v of $$('video')) if (v.closest('section') === sec && !reduce) v.play().catch(() => {}); else v.pause();
}

/* ================= steps 12-14 ================= */
const VPC = { vp: C.rma, both: C.geo };
/** A path from above: [heading deg, span cm, bend cm, bends] as in paths.py; ahead = up, left = left. Returns the end point. */
function drawPath(s, [hd, span, off, bends], cx, cy, k, attrs) {
  const h = hd * Math.PI / 180, P = [];
  for (let i = 0; i <= 48; i++) {
    const u = i / 48, a = span * u, l = off * Math.sin(bends * Math.PI * u);
    const x = a * Math.cos(h) - l * Math.sin(h), y = a * Math.sin(h) + l * Math.cos(h);
    P.push([cx - y * k, cy - x * k]);
  }
  add(s, 'polyline', { points: P.map(p => p.join(',')).join(' '), fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', ...attrs });
  return P[P.length - 1];
}
const practised = k => k === 'straight' || k === 'curve';
function figPaths() {
  const s = svg(560, 400, 'The eight kinds of path from above, all starting at the disk: the two practised kinds and six new ones');
  D.newPaths.forEach((p, i) => {
    const x = (i % 4) * 140, y = Math.floor(i / 4) * 195, cx = x + 92, cy = y + 150;
    drawPath(s, p.path, cx, cy, 5, { stroke: practised(p.k) ? C.mp : C.me, 'stroke-width': 3 });
    add(s, 'circle', { cx, cy, r: 6, fill: C.ink });
    add(s, 'text', { x: x + 70, y: y + 180, 'text-anchor': 'middle', 'font-size': 13 }, p.label);
  });
  add(s, 'text', { x: 280, y: 396, 'text-anchor': 'middle', 'font-size': 12, class: 'm', fill: C.muted }, 'from above, robot below · blue: practised · orange: new');
  $('#fig-paths').append(s);
}
function figVDisks() {
  const s = svg(560, 360, 'Practice disks: 2 to 4 cm radius, 50 to 300 g, grip with the table and with the tool from 0.4 to 1.5');
  [[2, 90], [3, 250], [4, 440]].forEach(([r, x]) => {
    add(s, 'circle', { cx: x, cy: 130, r: r * 20, fill: r === 3 ? C.me : '#24384a', stroke: r === 3 ? C.me : C.mp, 'stroke-width': 2 });
    add(s, 'text', { x, y: 240, 'text-anchor': 'middle', 'font-size': 14 }, r + ' cm' + (r === 3 ? ' · the old disk' : ''));
  });
  [['size', '2–4 cm radius'], ['weight', '50–300 g'], ['grip', '0.4–1.5, with the table and with the tool']].forEach(([a, b], i) => {
    add(s, 'text', { x: 30, y: 285 + i * 24, 'font-size': 14, class: 'm', fill: C.muted }, a);
    add(s, 'text', { x: 110, y: 285 + i * 24, 'font-size': 14 }, b);
  });
  $('#fig-vdisks').append(s);
}
function figVPaths() {
  const s = svg(560, 380, 'Practice paths before, straight ahead only, and in step 14, up to 90 degrees to either side and up to 22 cm long');
  const cx = 280, cy = 250, k = 9;
  for (let h = -90; h <= 90; h += 15) drawPath(s, [h, 22, 0, 1], cx, cy, k, { stroke: C.rma, 'stroke-width': 2, opacity: 0.45 });
  [-45, 45].forEach(h => [-6.5, 6.5].forEach(o => drawPath(s, [h, 22, o, 1], cx, cy, k, { stroke: C.rma, 'stroke-width': 2, opacity: 0.45 })));
  drawPath(s, [0, 14, 0, 1], cx, cy, k, { stroke: C.mp, 'stroke-width': 5 });
  [-4, 4].forEach(o => drawPath(s, [0, 14, o, 1], cx, cy, k, { stroke: C.mp, 'stroke-width': 5 }));
  add(s, 'circle', { cx, cy, r: 3 * k, fill: C.me });
  add(s, 'text', { x: 280, y: 335, 'text-anchor': 'middle', 'font-size': 14, fill: C.mp }, 'thick: the paths of every earlier step');
  add(s, 'text', { x: 280, y: 357, 'text-anchor': 'middle', 'font-size': 14, fill: C.rma }, 'thin: a sample of the practice paths of step 14');
  $('#fig-vpaths').append(s);
}
const sd = ([m, s]) => `${m.toFixed(1)} ± ${s.toFixed(1)} %`;
function pathSketch(el, p) {
  const s = svg(260, 240, `${p.label} from above, with the 2.5 cm band the disk must stay in`);
  const end = drawPath(s, p.path, 170, 200, 7, { stroke: '#16313a', 'stroke-width': 35 });
  drawPath(s, p.path, 170, 200, 7, { stroke: practised(p.k) ? C.mp : C.me, 'stroke-width': 3 });
  add(s, 'circle', { cx: 170, cy: 200, r: 21, fill: 'none', stroke: C.ink, 'stroke-width': 2 });
  add(s, 'circle', { cx: end[0], cy: end[1], r: 4, fill: C.ink });
  el.replaceChildren(s);
}
function demoPaths() {
  const N = D.newPaths;
  buttons($('#np-btn'), N.map(p => p.label), i => {
    const p = N[i];
    pathSketch($('#np-sketch'), p);
    const rows = [{ label: p.label, value: p.ok[0], color: practised(p.k) ? C.mp : BEST, text: sd(p.ok) }];
    if (p.vs) { const q = N.find(n => n.label === p.vs); rows.push({ label: q.label, value: q.ok[0], color: C.grey, text: sd(q.ok) }); }
    bars($('#np-chart'), rows, { w: 620, labelW: 140 });
    $('#np-take').textContent = p.note + (p.d ? ` Change against the ${p.vs}: ${ci(p.d)} points.` : '');
  });
  bars($('#np-fail'), N.map(p => ({ label: p.label, value: p.fail[0] + p.fail[1] + p.fail[2], color: practised(p.k) ? C.mp : C.me,
    text: `${p.fail[0]} off the path · ${p.fail[1]} not finished · ${p.fail[2]} no stable finish` })), { w: 880, labelW: 140, unit: '%' });
}
const VD = [['shape + memory, varied disks', C.mp], ['shape alone, varied disks', C.px], ['final robot, one disk', BEST], ['shape alone, one disk', C.grey]];
function demoVDisks() {
  const O = D.varyDisks;
  buttons($('#vd-btn'), O.map(o => o.label), i => {
    const o = O[i];
    bars($('#vd-chart'), VD.map(([n, c], j) => ({ label: n, value: o.v[j][0], color: c, text: sd(o.v[j]) })), { w: 760, labelW: 230 });
    const [m, a, f, g] = o.v.map(v => v[0]);
    $('#vd-take').textContent = (i ? `${o.label}: ` : 'The disk every earlier robot practised with: ')
      + (m >= f ? `with memory, varied practice is ${pts(m - f)} points ahead of the final robot` : `with memory, varied practice is ${fmt(f - m)} points behind the final robot`)
      + `; without memory, ${a >= g ? pts(a - g) + ' points ahead of' : fmt(g - a) + ' points behind'} shape alone practised with one disk`
      + (o.tools < 48 ? `. ${48 - o.tools} of the 48 tools would touch this object at the start, so they are left out.` : '.');
  });
  const TAKE = {
    1: 'Shape + memory practised with varied disks, minus the final robot that practised with one (five training runs each). Coloured: the range excludes zero. No object is clearly easier; the new shapes are clearly harder.',
    3: 'Shape alone practised with varied disks, minus shape alone practised with one disk (three runs each). It gains 4–7 points on the training disk and most objects.',
  };
  pressGroup($('#vd-cmp'), dd => {
    const k = +dd.k;
    bars($('#vd-diff'), D.varyDiskDiffs.map(r => ({ label: r[0], value: r[k][0], color: r[k][1] > 0 || r[k][2] < 0 ? (k === 1 ? C.mp : C.px) : C.grey, text: ci(r[k]) })),
      { domain: k === 1 ? [-13, 9] : [-6, 20], w: 880, labelW: 220, rowH: 32 });
    $('#vd-diff-take').textContent = TAKE[k];
  });
  bars($('#vd-mem'), D.varyDiskDiffs.filter(r => r[2]).map(([l, , d]) => ({ label: l, value: d[0], color: d[1] > 0 || d[2] < 0 ? C.me : C.grey, text: ci(d) })), { domain: [-10, 4], w: 880, labelW: 220, rowH: 32 });
}
const VPN = [['varied paths', VPC.vp], ['varied disks and paths', VPC.both], ['final robot', BEST]];
function demoVPaths() {
  const N = D.newPaths;
  buttons($('#vp-btn'), N.map(p => p.label), i => {
    const p = N[i], v = D.varyPaths[p.k];
    bars($('#vp-chart'), VPN.map(([n, c], j) => ({ label: n, value: v[j][0], color: c, text: sd(v[j]) })), { w: 760, labelW: 210 });
    const d = v[0][0] - v[2][0];
    $('#vp-take').textContent = `${cap(p.label)}${practised(p.k) ? ', a path every robot practised' : p.k === 's_curve' ? ', never practised' : ', now practised'}: varied paths ${d >= 0 ? pts(d) : '−' + fmt(-d)} points against the final robot.`
      + (p.k === 'turned_90' ? ' The three training runs range widely here.' : '');
  });
  const TAKE = { 1: 'Large gains on the turned paths, a small cost on the usual ones, and nothing on the S-curve, which no robot practised.', 2: 'Varied disks on top of varied paths cost about 20 points on every kind of path, practised or not.' };
  pressGroup($('#vp-cmp'), dd => {
    const k = +dd.k;
    bars($('#vp-diff'), D.varyPathDiffs.map(r => ({ label: r[0], value: r[k][0], color: r[k][1] > 0 || r[k][2] < 0 ? (k === 1 ? VPC.vp : VPC.both) : C.grey, text: ci(r[k]) })),
      { domain: k === 1 ? [-45, 100] : [-50, 5], w: 880, labelW: 230 });
    $('#vp-diff-take').textContent = TAKE[k];
  });
  const s = svg(880, 300, D.practice.map(([l, v]) => `${l}: ${v.join(', ')} percent`).join('; ')), X = [110, 330, 550], Y = v => 250 - v * 2.2;
  [0, 25, 50, 75, 100].forEach(v => {
    add(s, 'line', { x1: 80, x2: 560, y1: Y(v), y2: Y(v), stroke: v ? '#1a2631' : C.line });
    add(s, 'text', { x: 72, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, class: 'm', fill: C.muted }, v + ' %');
  });
  ['rounds 400–499', 'rounds 700–799', 'last 100 rounds'].forEach((t, i) => add(s, 'text', { x: X[i], y: 285, 'text-anchor': 'middle', 'font-size': 13 }, t));
  D.practice.forEach(([l, v, gain], j) => {
    const c = [C.mp, VPC.vp, VPC.both][j];
    add(s, 'polyline', { points: v.map((y, i) => `${X[i]},${Y(y)}`).join(' '), fill: 'none', stroke: c, 'stroke-width': 2 });
    v.forEach((y, i) => add(s, 'circle', { cx: X[i], cy: Y(y), r: 5, fill: c }));
    add(s, 'text', { x: 570, y: Y(v[2]) + 5 + (j === 0 ? -8 : j === 1 ? 8 : 0), 'font-size': 13, fill: C.ink }, `${l} · +${gain.toFixed(1)} in the last 200`);
  });
  $('#vp-practice').append(s);
}

/* ================= start (last) ================= */
figPath(); figThree(); figPointNet(); figBoth(); figConfirm(); figTree(); figPosture(); figTrain(); figObjects(); figPaths(); figVDisks(); figVPaths();
demoRule(); demoThree(); demoPointNet(); demoAblate(); demoBoth(); board(); demoConfirm(); demoScale(); demoUse(); demoTools(); progress(); demoPosture(); demoTrain(); demoObjects(); demoNovel(); demoPaths(); demoVDisks(); demoVPaths(); checkB(); recap(); cast(); guides();
for (const s of sections) if (['toolcloud', 'resample', 'regions', 'novel'].includes(s.dataset.scene)) viewSwitch($('.stage', s));
$$('[data-ev]').forEach(b => b.addEventListener('click', () => b.closest('section').dispatchEvent(new CustomEvent(b.dataset.ev))));
// The slide across the middle of the window is the current one. Not an IntersectionObserver: its rootMargin is ignored when the page runs in a frame of another site (claude.ai).
let queued = false;
const track = () => { queued = false; const s = sections.find(s => s.getBoundingClientRect().bottom > innerHeight / 2); if (s) activate(s); };
for (const ev of ['scroll', 'resize']) addEventListener(ev, () => { if (!queued) { queued = true; requestAnimationFrame(track); } }, { passive: true });
activate(document.getElementById(location.hash.slice(1)) || sections[0]);
