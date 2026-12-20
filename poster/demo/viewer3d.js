// Rotatable replay of one recorded episode (scripts/scene_export.py's format), for picker.html.
// Bundled by build_picker.py (esbuild, three from lecture/node_modules) into window.Viewer3D.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const b64 = (s, Type) => {
  const bin = atob(s);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Type(bytes.buffer);
};
// The compact page hands over arrays it has already unpacked; the full page, base64 text.
const arr = (s, Type) => (typeof s === "string" ? b64(s, Type) : s);

// MuJoCo quaternions are w x y z; three.js takes x y z w.
const quat = (q, o = 0) => new THREE.Quaternion(q[o + 1], q[o + 2], q[o + 3], q[o]);

// The tool and the object have fixed colours (effector_geometry/mjcf.py, mjlab_scene.py):
// every other body belongs to the arm, which "see-through" makes translucent.
const TOOL_BLUE = [0.10, 0.40, 0.83], OBJECT_ORANGE = [0.95, 0.38, 0.08];
const near = (c, ref) => ref.every((v, i) => Math.abs(c[i] - v) < 0.02);

const geometryCache = new Map();
function meshGeometry(hash, meshes) {
  if (geometryCache.has(hash)) return geometryCache.get(hash);
  const [v, f] = meshes[hash];
  let g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(arr(v, Float32Array), 3));
  g.setIndex(new THREE.BufferAttribute(arr(f, Uint32Array), 1));
  // Small convex parts (tools, objects) look right with flat faces; the arm's fine meshes smooth.
  if (g.index.count < 6000) g = g.toNonIndexed();
  g.computeVertexNormals();
  geometryCache.set(hash, g);
  return g;
}

function primitive(type, s) {
  switch (type) {
    case "box": return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    case "sphere": return new THREE.SphereGeometry(s[0], 32, 16);
    case "ellipsoid": return new THREE.SphereGeometry(1, 32, 16).scale(s[0], s[1], s[2]);
    case "cylinder": return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 48).rotateX(Math.PI / 2);
    case "capsule": return new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 24).rotateX(Math.PI / 2);
  }
  return null;
}

function floorTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const x = c.getContext("2d");
  x.fillStyle = "#2c4a73"; x.fillRect(0, 0, 128, 128);
  x.fillStyle = "#223b5e"; x.fillRect(0, 0, 64, 64); x.fillRect(64, 64, 64, 64);
  x.strokeStyle = "rgba(255,255,255,.55)"; x.lineWidth = 2; x.strokeRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(20, 20);
  t.anisotropy = 8;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// Pictures of the tools alone, for the tool grid: every geom of the body that carries the tool's
// blue parts (the head, the support and the dark mount), posed as at the episode's start and seen
// from the video's side, on a transparent background (PNG). One renderer for all, freed afterwards.
export function toolPictures(clips, meshes, size = 224) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(size, size, false);
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x1b2540, 2.0));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.001, 10);
  camera.up.set(0, 0, 1);
  const az = THREE.MathUtils.degToRad(230), el = THREE.MathUtils.degToRad(-15);
  const forward = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
  const pictures = clips.map(data => {
    const tool = new Set(data.geoms.filter(g => near(g.rgba, TOOL_BLUE)).map(g => g.body));
    const poses = arr(data.poses, Float32Array);
    const group = new THREE.Group();
    const parts = new Map();
    for (const g of data.geoms) {
      if (!tool.has(g.body)) continue;
      const geo = g.mesh ? meshGeometry(g.mesh, meshes) : primitive(g.type, g.size);
      if (!geo) continue;
      if (!parts.has(g.body)) {
        const b = new THREE.Group(), o = g.body * 7;  // frame 0
        b.position.set(poses[o], poses[o + 1], poses[o + 2]);
        b.quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
        group.add(b); parts.set(g.body, b);
      }
      const [r, gr, bl] = g.rgba;
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(r, gr, bl, THREE.SRGBColorSpace), roughness: 0.5, metalness: 0.05 }));
      m.position.fromArray(g.pos);
      m.quaternion.copy(quat(g.quat));
      parts.get(g.body).add(m);
    }
    scene.add(group);
    const sphere = new THREE.Box3().setFromObject(group).getBoundingSphere(new THREE.Sphere());
    const distance = sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.08;
    camera.position.copy(sphere.center).addScaledVector(forward, -distance);
    camera.lookAt(sphere.center);
    sun.position.copy(camera.position).add(new THREE.Vector3(0.3, 0.2, 0.6));
    renderer.render(scene, camera);
    const url = renderer.domElement.toDataURL("image/png");
    scene.remove(group);
    group.traverse(o => { if (o.material) o.material.dispose(); });
    return url;
  });
  renderer.dispose();
  renderer.forceContextLoss();
  return pictures;
}

export function create(host) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const canvas = renderer.domElement;
  canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:grab";

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#111a33");
  const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.01, 50);
  camera.up.set(0, 0, 1); // MuJoCo's world: z up
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.minDistance = 0.15;
  controls.maxDistance = 4;
  controls.maxPolarAngle = Math.PI / 2 - 0.02; // stay above the floor

  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x1b2540, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(1.2, -0.8, 2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.1, far: 6 });
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12),
    new THREE.MeshStandardMaterial({ map: floorTexture(), roughness: 0.9 }));
  floor.receiveShadow = true;
  scene.add(floor);

  let world = null, clip = null, bodies = [], poses = null, trailDots = [], frame = 0, arm = [], seeThrough = false;
  let playing = true, rate = 1, clock = 0, last = performance.now(), onFrame = null;

  function clear() {
    if (!world) return;
    scene.remove(world);
    world.traverse(o => { if (o.material) o.material.dispose(); });
    world = null;
  }

  function show(data, meshes) {
    clear();
    clip = data;
    world = new THREE.Group();
    poses = arr(data.poses, Float32Array);
    bodies = Array.from({ length: data.bodies }, () => new THREE.Group());
    bodies.forEach(b => world.add(b));
    const keep = new Set(data.geoms.filter(g => near(g.rgba, TOOL_BLUE) || near(g.rgba, OBJECT_ORANGE)).map(g => g.body));
    arm = [];
    for (const g of data.geoms) {
      const geo = g.mesh ? meshGeometry(g.mesh, meshes) : primitive(g.type, g.size);
      if (!geo) continue;
      const [r, gr, bl, a] = g.rgba;
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(r, gr, bl, THREE.SRGBColorSpace),
        roughness: 0.55, metalness: 0.05, transparent: a < 1, opacity: a,
      });
      const m = new THREE.Mesh(geo, mat);
      m.position.fromArray(g.pos);
      m.quaternion.copy(quat(g.quat));
      m.castShadow = m.receiveShadow = true;
      bodies[g.body].add(m);
      if (!keep.has(g.body)) arm.push(m);
    }
    applySeeThrough();
    const z = data.z;
    floor.position.z = z - 0.002;
    const path = b64(data.path, Float32Array);
    const pts = [];
    for (let i = 0; i < path.length; i += 2) pts.push(new THREE.Vector3(path[i], path[i + 1], z));
    const green = new THREE.MeshBasicMaterial({ color: 0x1fbf40 });
    world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x1fbf40 })));
    const small = new THREE.SphereGeometry(0.003, 12, 8), big = new THREE.SphereGeometry(0.008, 16, 12);
    pts.forEach((p, i) => { if (i % 2 === 0) { const s = new THREE.Mesh(small, green); s.position.copy(p); world.add(s); } });
    const marks = b64(data.marks, Float32Array);
    for (let i = 0; i < marks.length; i += 2) {
      const s = new THREE.Mesh(big, green); s.position.set(marks[i], marks[i + 1], z); world.add(s);
    }
    const trail = b64(data.trail, Float32Array);
    const blue = new THREE.MeshBasicMaterial({ color: 0x2673f2 }), dot = new THREE.SphereGeometry(0.004, 12, 8);
    trailDots = [];
    for (let i = 0; i < trail.length; i += 2) {
      const s = new THREE.Mesh(dot, blue); s.position.set(trail[i], trail[i + 1], z + 0.001); s.visible = false;
      world.add(s); trailDots.push(s);
    }
    scene.add(world);

    // Start from the video's camera: 0.9 m away, azimuth 230 and elevation -28 degrees,
    // looking at the path's middle 12 cm above the floor.
    const centre = pts.reduce((a, p) => a.add(p), new THREE.Vector3()).multiplyScalar(1 / pts.length);
    centre.z = z + 0.12;
    home = { target: centre.clone(), position: cameraFrom(centre, 0.9, 230, -28) };
    sun.target.position.copy(centre);
    if (!keepView) resetView();
    keepView = false;
    clock = 0; frame = -1;
    setFrame(0);
  }

  function applySeeThrough() {
    for (const m of arm) {
      m.material.userData.opacity ??= m.material.opacity;
      m.material.transparent = seeThrough || m.material.userData.opacity < 1;
      m.material.opacity = seeThrough ? 0.22 : m.material.userData.opacity;
      m.material.depthWrite = !seeThrough;
      m.castShadow = !seeThrough;
      m.material.needsUpdate = true;
    }
  }

  let home = null, keepView = false;
  function cameraFrom(target, distance, azimuth, elevation) {
    const az = THREE.MathUtils.degToRad(azimuth), el = THREE.MathUtils.degToRad(elevation);
    const forward = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
    return target.clone().addScaledVector(forward, -distance);
  }
  function resetView(view = "video") {
    if (!home) return;
    const t = home.target;
    const pos = view === "top" ? t.clone().add(new THREE.Vector3(0, -0.001, 0.6))
      : view === "side" ? cameraFrom(t, 0.9, 230 - 90, -12) : home.position;
    controls.target.copy(t);
    camera.position.copy(pos);
    controls.update();
  }

  function setFrame(f) {
    if (!clip) return;
    f = Math.max(0, Math.min(clip.frames - 1, f));
    if (f === frame) return;
    frame = f;
    const n = clip.bodies, o0 = f * n * 7;
    for (let b = 0; b < n; b++) {
      const o = o0 + b * 7;
      bodies[b].position.set(poses[o], poses[o + 1], poses[o + 2]);
      bodies[b].quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
    }
    const shown = clip.trail_count[f];
    trailDots.forEach((d, i) => { d.visible = i < shown; });
    if (onFrame) onFrame(frame, clip.frames);
  }

  function resize() {
    const r = host.getBoundingClientRect();
    if (!r.width || !r.height) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);

  renderer.setAnimationLoop(now => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (clip && playing) {
      clock += dt * rate;
      const total = clip.frames / clip.fps;
      if (clock >= total + 1) clock = 0; // hold the last frame for a second, then loop
      setFrame(Math.floor(clock * clip.fps));
    }
    controls.update();
    renderer.render(scene, camera);
  });

  return {
    canvas,
    attach(el) { host = el; el.prepend(canvas); observer.disconnect(); observer.observe(el); resize(); },
    show, resetView,
    setSeeThrough(on) { seeThrough = on; applySeeThrough(); },
    keepNextView() { keepView = true; },
    restart() { clock = 0; frame = -1; setFrame(0); playing = true; },
    setPlaying(p) { playing = p; },
    get playing() { return playing; },
    setRate(r) { rate = r; },
    seek(fraction) { if (clip) { clock = fraction * clip.frames / clip.fps; setFrame(Math.floor(clock * clip.fps)); } },
    set onFrame(fn) { onFrame = fn; },
  };
}
