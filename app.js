// Great Circle — interactive globe of countries, capitals and great-circle distances.
// three.js, no build step. Data: Natural Earth (borders, capitals, peaks), NASA Blue Marble.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const EARTH_KM = 6371.0088;
const REAL_K = (8.848 / EARTH_KM) / 0.95;   // globe units per elevation-texture unit at 1×
const DEG = Math.PI / 180;
const COL = { from: 0xe2a93b, to: 0x3cc7b8, course: 0xe8508a };
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (s) => document.querySelector(s);

const S = {
  style: 'satellite', exag: 14, spin: false, from: null, to: null, near: false, hover: null,
  layers: { borders: true, countries: true, capitals: true, mountains: true, oceans: true, grid: false, atmosphere: true },
};

// ------------------------------------------------------------------ helpers
const ll2vec = (lat, lon, r = 1) => {
  const la = lat * DEG, lo = lon * DEG;
  return new THREE.Vector3(Math.cos(la) * Math.cos(lo) * r, Math.sin(la) * r, -Math.cos(la) * Math.sin(lo) * r);
};
const vec2ll = (v) => {
  const n = v.clone().normalize();
  return [Math.asin(THREE.MathUtils.clamp(n.y, -1, 1)) / DEG, Math.atan2(-n.z, n.x) / DEG];
};
function haversine(a, b) {
  const p1 = a[0] * DEG, p2 = b[0] * DEG, dl = (b[1] - a[1]) * DEG;
  const h = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * EARTH_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}
function bearing(a, b) {
  const p1 = a[0] * DEG, p2 = b[0] * DEG, dl = (b[1] - a[1]) * DEG;
  const x = Math.sin(dl) * Math.cos(p2);
  const y = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
  return (Math.atan2(x, y) / DEG + 360) % 360;
}
const COMPASS = ['north', 'north-northeast', 'northeast', 'east-northeast', 'east', 'east-southeast', 'southeast',
  'south-southeast', 'south', 'south-southwest', 'southwest', 'west-southwest', 'west', 'west-northwest',
  'northwest', 'north-northwest'];
const compass = (b) => COMPASS[Math.floor((b + 11.25) / 22.5) % 16];
const fmt = (n) => Math.round(n).toLocaleString('en-US');
function fmtPop(n) {
  if (!n) return 'not recorded';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} billion`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} million`;
  if (n >= 1e3) return `${Math.round(n / 1e3)} thousand`;
  return String(n);
}
function fmtGdp(m) {
  if (!m || m <= 0) return null;
  if (m >= 1e6) return `$${(m / 1e6).toFixed(2)} trillion`;
  if (m >= 1e3) return `$${(m / 1e3).toFixed(1)} billion`;
  return `$${Math.round(m)} million`;
}
function flightTime(km) {
  const hrs = km / 850 + 0.5;
  let h = Math.floor(hrs), m = Math.round(((hrs - h) * 60) / 5) * 5;
  if (m === 60) { h += 1; m = 0; }
  return h ? `${h} h ${String(m).padStart(2, '0')} min` : `${m} min`;
}
const flag = (iso2) => (iso2 && iso2.length === 2
  ? String.fromCodePoint(...[...iso2.toUpperCase()].map((c) => 127397 + c.charCodeAt(0))) : '');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const norm = (s) => String(s ?? '').normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
const SMALL_WORDS = new Set(['of', 'the', 'and', 'de', 'del', 'la']);
const titleCase = (s) => s.toLowerCase().split(/(\s+|-)/)
  .map((w, i) => (i > 0 && SMALL_WORDS.has(w) ? w : w.charAt(0).toUpperCase() + w.slice(1))).join('')
  .replace(/\bMts\b/, 'Mountains');

function pixelsOf(img) {
  const c = document.createElement('canvas');
  c.width = img.width;
  c.height = img.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, c.width, c.height).data;
  const a = new Uint8Array(c.width * c.height);
  for (let i = 0; i < a.length; i++) a[i] = d[i * 4];
  return { w: c.width, h: c.height, a };
}

let D, TOPO, IDS, BY_ID, BY_A3, WITH_CAP;

function height01(lat, lon) {
  const { w, h, a } = TOPO;
  const x = ((lon + 180) / 360) * w - 0.5;
  const y = Math.min(Math.max(((90 - lat) / 180) * h - 0.5, 0), h - 1.001);
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const xa = ((x0 % w) + w) % w, xb = (xa + 1) % w, y1 = Math.min(y0 + 1, h - 1);
  return (a[y0 * w + xa] * (1 - fx) * (1 - fy) + a[y0 * w + xb] * fx * (1 - fy) +
          a[y1 * w + xa] * (1 - fx) * fy + a[y1 * w + xb] * fx * fy) / 255;
}
function heightMax(lat, lon, rad) {
  let m = 0;
  const k = rad / Math.max(0.2, Math.cos(lat * DEG));
  for (let i = -3; i <= 3; i++) for (let j = -3; j <= 3; j++) {
    m = Math.max(m, height01(THREE.MathUtils.clamp(lat + (i / 3) * rad, -90, 90), lon + (j / 3) * k));
  }
  return m;
}
const exagK = () => S.exag * REAL_K;
const surfaceR = (lat, lon, lift = 0) => 1 + height01(lat, lon) * exagK() + lift;
const lineLift = () => 0.0012 + exagK() * 0.3;

function idAt(lat, lon) {
  const { w, h, a } = IDS;
  const x = (((Math.floor(((lon + 180) / 360) * w)) % w) + w) % w;
  const y = Math.min(h - 1, Math.max(0, Math.floor(((90 - lat) / 180) * h)));
  return a[y * w + x];
}
function countryAt(lat, lon) {
  const id = idAt(lat, lon);
  if (id) return BY_ID.get(id);
  const p = ll2vec(lat, lon);
  let best = null, bestAng = 1.3 * DEG;
  for (const c of D.countries) {
    for (const ll of [c.capital_ll, c.label]) {
      if (!ll) continue;
      const ang = p.angleTo(ll2vec(ll[0], ll[1]));
      if (ang < bestAng) { best = c; bestAng = ang; }
    }
  }
  return best;
}
function waterNameAt(lat, lon) {
  const p = ll2vec(lat, lon);
  let best = null, bestAng = 30 * DEG;
  for (const o of D.oceans) {
    const ang = p.angleTo(ll2vec(o.lat, o.lon)) * (o.rank === 0 ? 1 : 0.55);
    if (ang < bestAng) { best = o; bestAng = ang; }
  }
  return best ? titleCase(best.name) : 'Open ocean';
}
function countryRank(c) {
  let r = c.min_label <= 3 ? 0 : c.min_label <= 4 ? 1 : c.min_label <= 5 ? 2 : c.min_label <= 6 ? 3 : 4;
  // small countries wait until you zoom in, whatever Natural Earth's label rank says
  if (c.area_km2 < 3000) r = Math.max(r, 4);
  else if (c.area_km2 < 30000) r = Math.max(r, 3);
  else if (c.area_km2 < 110000) r = Math.max(r, 2);
  return r;
}

// ------------------------------------------------------------------ renderer + scene
const canvas = $('#globe');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
} catch (err) {
  const l = $('#loading');
  l.textContent = 'This browser can’t show the 3D globe because WebGL is turned off or unsupported.';
  l.classList.add('error');
  throw err;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0b1a33, 1);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.01, 400);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
controls.minDistance = 1.14;
controls.maxDistance = 7;
controls.zoomSpeed = 0.9;

const globe = new THREE.Group();
scene.add(globe);

const narrow = () => innerWidth <= 760;
const OBSTACLES = ['.mast', '.route', '.instruments', '#layers'].map((s) => document.querySelector(s));
// the open sky left for the globe once the route card is in place
function freeArea() {
  const W = innerWidth, H = innerHeight;
  const route = $('#route').getBoundingClientRect();
  if (!narrow()) return { w: W - route.width - 48, h: H, dx: route.width / 2 + 4, dy: 0 };
  const rh = Math.min(route.height, H * 0.44);
  return { w: W, h: H - rh - 70, dx: 0, dy: rh / 2 - 20 };
}
// distance at which the whole Earth fills most of that space
function homeDistance() {
  const { w, h } = freeArea();
  const rPx = 0.43 * Math.max(120, Math.min(w, h));
  const t = (rPx / (innerHeight / 2)) * Math.tan((camera.fov / 2) * DEG);
  return THREE.MathUtils.clamp(1 / Math.sin(Math.atan(t)), 2.2, 7);
}
camera.position.copy(ll2vec(22, 18).multiplyScalar(homeDistance()));
camera.lookAt(0, 0, 0);

// stars
{
  const n = 3200, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(120 + Math.random() * 60);
    pos.set([v.x, v.y, v.z], i * 3);
    const b = 0.35 + Math.random() ** 3 * 0.65;
    col.set([b, b * (0.92 + Math.random() * 0.08), b * (0.9 + Math.random() * 0.1)], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, sizeAttenuation: false, vertexColors: true })));
}

// ------------------------------------------------------------------ earth shader
const earthVert = /* glsl */`
  uniform sampler2D topoTex;
  uniform float uExag;
  varying vec2 vUv;
  varying vec3 vDir;
  varying vec3 vDirW;
  varying vec3 vEastW;
  varying vec3 vNorthW;
  varying vec3 vWorldPos;
  void main() {
    vUv = uv;
    vec3 dir = normalize(position);
    float h = texture2D(topoTex, uv).r;
    vec3 e = vec3(dir.z, 0.0, -dir.x);
    float el = length(e);
    vec3 east = el > 1e-5 ? e / el : vec3(1.0, 0.0, 0.0);
    mat3 m = mat3(modelMatrix);
    vDir = dir;
    vDirW = m * dir;
    vEastW = m * east;
    vNorthW = m * cross(dir, east);
    vec4 wp = modelMatrix * vec4(dir * (1.0 + h * uExag), 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;

const earthFrag = /* glsl */`
  uniform sampler2D satTex;
  uniform sampler2D polTex;
  uniform sampler2D idsTex;
  uniform sampler2D topoTex;
  uniform sampler2D landTex;
  uniform float uExag, uPol, uTer, uGrid, uSelA, uSelB, uHover, uAtmo, uRelief;
  uniform vec3 uLight;
  varying vec2 vUv;
  varying vec3 vDir;
  varying vec3 vDirW;
  varying vec3 vEastW;
  varying vec3 vNorthW;
  varying vec3 vWorldPos;

  vec3 ramp(float h) {
    vec3 c = mix(vec3(0.33, 0.52, 0.27), vec3(0.52, 0.65, 0.34), smoothstep(0.0, 0.12, h));
    c = mix(c, vec3(0.82, 0.76, 0.48), smoothstep(0.12, 0.30, h));
    c = mix(c, vec3(0.70, 0.52, 0.32), smoothstep(0.30, 0.48, h));
    c = mix(c, vec3(0.58, 0.47, 0.40), smoothstep(0.48, 0.66, h));
    c = mix(c, vec3(0.78, 0.76, 0.74), smoothstep(0.66, 0.82, h));
    return mix(c, vec3(0.97, 0.97, 0.99), smoothstep(0.82, 0.93, h));
  }
  float isId(float id, float v) { return 1.0 - step(0.5, abs(id - v)); }

  void main() {
    vec3 sat = texture2D(satTex, vUv).rgb;
    vec3 pol = texture2D(polTex, vUv).rgb;
    float id = floor(texture2D(idsTex, vUv).r * 255.0 + 0.5);
    float ocean = 1.0 - smoothstep(0.32, 0.68, texture2D(landTex, vUv).r);
    float h = texture2D(topoTex, vUv).r;
    float lake = (1.0 - ocean) * (1.0 - smoothstep(0.05, 0.1, distance(pol, vec3(0.549, 0.725, 0.882))));
    float sty = clamp(uPol + uTer, 0.0, 1.0);

    vec3 terr = mix(ramp(h), vec3(0.95, 0.96, 0.98), smoothstep(0.62, 0.85, sat.b));
    vec3 land = mix(sat, pol, uPol);
    land = mix(land, terr, uTer);
    land = mix(land, vec3(0.36, 0.58, 0.78), lake * uTer);

    float shelf = smoothstep(0.04, 0.22, dot(sat, vec3(0.3, 0.59, 0.11)));
    vec3 ocPol = mix(vec3(0.62, 0.77, 0.89), vec3(0.77, 0.88, 0.95), shelf);
    vec3 ocTer = mix(vec3(0.07, 0.19, 0.38), vec3(0.24, 0.52, 0.68), shelf);
    vec3 oc = mix(mix(sat, ocPol, uPol), ocTer, uTer);
    vec3 base = mix(land, oc, ocean);

    if (uGrid > 0.0) {
      vec2 g = vec2(vUv.x * 24.0, vUv.y * 12.0);
      vec2 fw = max(fwidth(g), vec2(1e-4));
      vec2 d = abs(fract(g - 0.5) - 0.5) / fw;
      float line = 1.0 - min(min(d.x, d.y), 1.0);
      base = mix(base, mix(vec3(0.86, 0.92, 1.0), vec3(0.2, 0.3, 0.45), sty), line * 0.6);
    }

    float a = isId(id, uSelA), b = isId(id, uSelB), hv = isId(id, uHover);
    float anySel = max(step(0.5, uSelA), step(0.5, uSelB));
    base *= 1.0 - anySel * (1.0 - max(a, b)) * (1.0 - ocean) * 0.33;
    base = mix(base, vec3(0.886, 0.663, 0.231), a * 0.5);
    base = mix(base, vec3(0.235, 0.78, 0.72), b * 0.5);
    base = mix(base, vec3(1.0), hv * (1.0 - max(a, b)) * 0.22);

    float du = 1.0 / 2048.0, dv = 1.0 / 1024.0;
    float sE = (texture2D(topoTex, vUv + vec2(du, 0.0)).r - texture2D(topoTex, vUv - vec2(du, 0.0)).r)
               * uExag / (2.0 * du * 6.2831853 * max(length(vDir.xz), 0.08));
    float sN = (texture2D(topoTex, vUv + vec2(0.0, dv)).r - texture2D(topoTex, vUv - vec2(0.0, dv)).r)
               * uExag / (2.0 * dv * 3.1415927);
    vec3 up = normalize(vDirW);
    vec3 n = normalize(up - normalize(vEastW) * sE * uRelief - normalize(vNorthW) * sN * uRelief);

    float diff = max(dot(n, uLight), 0.0);
    float amb = mix(0.36, 0.58, sty);
    vec3 col = base * (amb + (1.12 - amb) * diff);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 H = normalize(uLight + V);
    col += pow(max(dot(up, H), 0.0), 70.0) * max(ocean, lake) * mix(0.38, 0.08, sty);
    col += vec3(0.35, 0.6, 1.0) * pow(1.0 - max(dot(up, V), 0.0), 3.0) * mix(0.42, 0.12, sty) * uAtmo;
    col += (vec3(0.886, 0.663, 0.231) * a + vec3(0.235, 0.78, 0.72) * b) * 0.06;
    gl_FragColor = vec4(col, 1.0);
  }`;

const earthUniforms = {
  satTex: { value: null }, polTex: { value: null }, idsTex: { value: null }, topoTex: { value: null }, landTex: { value: null },
  uExag: { value: exagK() }, uPol: { value: 0 }, uTer: { value: 0 }, uGrid: { value: 0 },
  uSelA: { value: -10 }, uSelB: { value: -10 }, uHover: { value: -10 }, uAtmo: { value: 1 }, uRelief: { value: 1.6 },
  uLight: { value: new THREE.Vector3(1, 1, 1).normalize() },
};

// atmosphere glow: back faces of a slightly larger sphere, brightest at the Earth's edge
const ATMO_SCALE = 1.12;
const atmo = new THREE.Mesh(
  new THREE.SphereGeometry(1, 96, 48),
  new THREE.ShaderMaterial({
    uniforms: { edge: { value: Math.sqrt(1 - 1 / ATMO_SCALE ** 2) } },
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main() { vN = normalize(normalMatrix * normal); vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float edge; varying vec3 vN; varying vec3 vV;
      void main() { float i = pow(clamp(-dot(vN, vV) / edge, 0.0, 1.0), 3.0);
        gl_FragColor = vec4(vec3(0.32, 0.58, 1.0) * i * 0.95, 1.0); }`,
    side: THREE.BackSide, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
  }),
);
atmo.scale.setScalar(ATMO_SCALE);
scene.add(atmo);

// ------------------------------------------------------------------ fat lines
const lineMats = [];
function lineMat(opts) {
  const m = new LineMaterial({ linewidth: 1, transparent: true, depthWrite: false, ...opts });
  m.polygonOffset = true;
  m.polygonOffsetFactor = -2;
  m.polygonOffsetUnits = -2;
  m.resolution.set(innerWidth, innerHeight);
  lineMats.push(m);
  return m;
}
const borderMat = lineMat({ color: 0xffffff, opacity: 0.55, linewidth: 1 });
const coastMat = lineMat({ color: 0x2f5373, opacity: 0.5, linewidth: 1 });
const outlineMatA = lineMat({ color: COL.from, linewidth: 2.6, opacity: 1 });
const outlineMatB = lineMat({ color: COL.to, linewidth: 2.6, opacity: 1 });
const arcMat = lineMat({ color: COL.course, linewidth: 3.2, opacity: 1 });
const nearMat = lineMat({ color: COL.course, linewidth: 1.6, opacity: 0.75 });

const borders = new LineSegments2(new LineSegmentsGeometry(), borderMat);
const coasts = new LineSegments2(new LineSegmentsGeometry(), coastMat);
const outlineA = new LineSegments2(new LineSegmentsGeometry(), outlineMatA);
const outlineB = new LineSegments2(new LineSegmentsGeometry(), outlineMatB);
const arc = new Line2(new LineGeometry(), arcMat);
for (const o of [borders, coasts, outlineA, outlineB, arc]) { o.frustumCulled = false; globe.add(o); }
outlineA.visible = outlineB.visible = arc.visible = false;
const nearArcs = [];

let BORDER_LL = null, COAST_LL = null;   // flat [lat0, lon0, lat1, lon1, ...]

function classifyOutlines() {
  const b = [], c = [];
  for (const rings of Object.values(D.outlines)) {
    for (const ring of rings) {
      for (let k = 0; k < ring.length - 1; k++) {
        const [lo0, la0] = ring[k], [lo1, la1] = ring[k + 1];
        if (Math.abs(lo1 - lo0) > 180) continue;
        const mla = (la0 + la1) / 2, mlo = (lo0 + lo1) / 2;
        const cl = Math.max(0.2, Math.cos(mla * DEG));
        let dx = (lo1 - lo0) * cl, dy = la1 - la0;
        const len = Math.hypot(dx, dy) || 1;
        dx /= len; dy /= len;
        const off = 0.14;
        const s1 = idAt(mla - dx * off, mlo + (dy * off) / cl);
        const s2 = idAt(mla + dx * off, mlo - (dy * off) / cl);
        const target = s1 && s2 ? b : c;
        const steps = Math.max(1, Math.ceil(Math.max(Math.abs(lo1 - lo0), Math.abs(la1 - la0)) / 0.5));
        for (let s = 0; s < steps; s++) {
          const t0 = s / steps, t1 = (s + 1) / steps;
          target.push(la0 + (la1 - la0) * t0, lo0 + (lo1 - lo0) * t0, la0 + (la1 - la0) * t1, lo0 + (lo1 - lo0) * t1);
        }
      }
    }
  }
  BORDER_LL = new Float32Array(b);
  COAST_LL = new Float32Array(c);
}

function llToXYZ(ll, lift) {
  const out = new Float32Array((ll.length / 2) * 3);
  const k = exagK();
  for (let i = 0, j = 0; i < ll.length; i += 2, j += 3) {
    const lat = ll[i], lon = ll[i + 1];
    const r = 1 + height01(lat, lon) * k + lift;
    const la = lat * DEG, lo = lon * DEG;
    out[j] = Math.cos(la) * Math.cos(lo) * r;
    out[j + 1] = Math.sin(la) * r;
    out[j + 2] = -Math.cos(la) * Math.sin(lo) * r;
  }
  return out;
}
function rebuildBorders() {
  borders.geometry.setPositions(llToXYZ(BORDER_LL, lineLift()));
  coasts.geometry.setPositions(llToXYZ(COAST_LL, lineLift()));
}
function outlineLL(c) {
  const out = [];
  for (const ring of D.outlines[String(c.id)] || []) {
    for (let k = 0; k < ring.length - 1; k++) {
      const [lo0, la0] = ring[k], [lo1, la1] = ring[k + 1];
      if (Math.abs(lo1 - lo0) > 180) continue;
      const steps = Math.max(1, Math.ceil(Math.max(Math.abs(lo1 - lo0), Math.abs(la1 - la0)) / 0.5));
      for (let s = 0; s < steps; s++) {
        const t0 = s / steps, t1 = (s + 1) / steps;
        out.push(la0 + (la1 - la0) * t0, lo0 + (lo1 - lo0) * t0, la0 + (la1 - la0) * t1, lo0 + (lo1 - lo0) * t1);
      }
    }
  }
  return new Float32Array(out);
}
function setOutline(obj, c) {
  obj.visible = !!c;
  if (c) obj.geometry.setPositions(llToXYZ(outlineLL(c), lineLift() * 1.4 + 0.0008));
}

function arcPoints(a, b, peakScale = 1, n = 128) {
  const va = ll2vec(a[0], a[1]), vb = ll2vec(b[0], b[1]);
  const om = va.angleTo(vb);
  const q = new THREE.Quaternion().setFromUnitVectors(va, vb);
  const qi = new THREE.Quaternion();
  const ha = height01(a[0], a[1]) * exagK(), hb = height01(b[0], b[1]) * exagK();
  const peak = (0.015 + om * 0.13) * peakScale;
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    qi.slerpQuaternions(new THREE.Quaternion(), q, t);
    const v = va.clone().applyQuaternion(qi);
    const r = 1 + ha * (1 - t) + hb * t + lineLift() + peak * Math.sin(Math.PI * t);
    pts.push(v.multiplyScalar(r));
  }
  return { pts, om, peak };
}

// pins at the two capitals, and a small dot travelling along the course
function makePin(color) {
  const g = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ color });
  const needle = new THREE.Mesh(new THREE.CylinderGeometry(0.0012, 0.0004, 0.034, 8), mat);
  needle.position.y = 0.017;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.0075, 20, 12), mat);
  head.position.y = 0.038;
  g.add(needle, head);
  g.visible = false;
  globe.add(g);
  return g;
}
const pinA = makePin(COL.from), pinB = makePin(COL.to);
const arcDot = new THREE.Mesh(new THREE.SphereGeometry(0.006, 16, 10), new THREE.MeshBasicMaterial({ color: 0xffd1e2 }));
arcDot.visible = false;
globe.add(arcDot);
let arcPts = null;

function placePin(pin, c) {
  pin.visible = !!(c && c.capital_ll);
  if (!pin.visible) return;
  const [lat, lon] = c.capital_ll;
  const dir = ll2vec(lat, lon);
  pin.position.copy(dir).multiplyScalar(surfaceR(lat, lon));
  pin.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
}

// ------------------------------------------------------------------ labels
const labelLayer = $('#labels');
const LABELS = [];
let arcLabel = null;
const nearLabels = [];

function addLabel({ kind, text, html, lat, lon, rank, angle = 0, cid = 0, anchor = 'center', prio, extraClass = '' }) {
  const el = document.createElement('div');
  el.className = `lbl ${kind} r${rank} ${extraClass}`.trim();
  if (html) el.innerHTML = html; else el.textContent = text;
  labelLayer.appendChild(el);
  const L = { el, kind, rank, lat, lon, angle, cid, anchor, prio, w: 0, h: 0, ax: 0, on: false, local: new THREE.Vector3(), lift: 0.004 };
  LABELS.push(L);
  return L;
}

function buildLabels() {
  for (const c of D.countries) {
    const r = countryRank(c);
    addLabel({ kind: 'country', text: c.name, lat: c.label[0], lon: c.label[1], rank: r, cid: c.id, prio: r * 10 });
    if (c.capital) {
      addLabel({ kind: 'capital', html: `<i></i><span>${esc(c.capital)}</span>`, lat: c.capital_ll[0], lon: c.capital_ll[1],
        rank: r, cid: c.id, anchor: 'left', prio: (r + 1) * 10 + 2 });
    }
  }
  for (const o of D.oceans) {
    addLabel({ kind: 'ocean', text: titleCase(o.name), lat: o.lat, lon: o.lon, rank: o.rank, angle: o.angle, prio: o.rank * 10 + 1 });
  }
  for (const r of D.ranges) {
    addLabel({ kind: 'range', text: titleCase(r.name), lat: r.lat, lon: r.lon, rank: r.rank, angle: r.angle, prio: (r.rank + 1) * 10 + 3 });
  }
  for (const p of D.peaks) {
    addLabel({ kind: 'peak', html: `<b>▲</b>${esc(p.name)} ${fmt(p.elev)} m`, lat: p.ll[0], lon: p.ll[1], rank: p.rank,
      anchor: 'left', prio: (p.rank + 1) * 10 + 4 });
  }
  LABELS.sort((a, b) => a.prio - b.prio);

  arcLabel = document.createElement('div');
  arcLabel.className = 'lbl arc';
  labelLayer.appendChild(arcLabel);
  for (let i = 0; i < 8; i++) {
    const el = document.createElement('div');
    el.className = 'lbl near';
    labelLayer.appendChild(el);
    nearLabels.push({ el, pos: new THREE.Vector3(), on: false });
  }
}

function measureLabels() {
  for (const L of LABELS) {
    L.w = L.el.offsetWidth;
    L.h = L.el.offsetHeight;
    L.ax = L.anchor === 'left' ? (L.kind === 'capital' ? 3 : 5) : L.w / 2;
    L.hrad = (L.w / 2) / 900 * 60;   // rough angular half-width for the terrain check, degrees
  }
  placeLabelAnchors();
}

function placeLabelAnchors() {
  const k = exagK();
  for (const L of LABELS) {
    if (L.hmax === undefined) L.hmax = heightMax(L.lat, L.lon, Math.min(4, Math.max(0.3, L.hrad || 1)));
    L.local.copy(ll2vec(L.lat, L.lon)).multiplyScalar(1 + L.hmax * k + L.lift + k * 0.1);
  }
}

function lodLevel(alt) {
  return alt > 1.6 ? 0 : alt > 1.0 ? 1 : alt > 0.6 ? 2 : alt > 0.32 ? 3 : 4;
}
function gate(L, lvl) {
  switch (L.kind) {
    case 'country': return S.layers.countries && L.rank <= lvl + 2;
    case 'capital': return S.layers.capitals && L.rank + 1 <= lvl;
    case 'ocean': return S.layers.oceans && L.rank <= lvl + 1;
    case 'range': return S.layers.mountains && L.rank <= lvl;
    case 'peak': return S.layers.mountains && (L.rank === 1 ? lvl >= 2 : lvl >= 3);
    default: return true;
  }
}

const _w = new THREE.Vector3(), _c = new THREE.Vector3(), _p = new THREE.Vector3(), _t = new THREE.Vector3();
function screenOf(local, out) {
  _w.copy(local).applyMatrix4(globe.matrixWorld);
  _c.subVectors(camera.position, _w);
  const facing = _w.dot(_c) / (_w.length() * _c.length());
  _p.copy(_w).project(camera);
  out.x = (_p.x * 0.5 + 0.5) * innerWidth;
  out.y = (-_p.y * 0.5 + 0.5) * innerHeight;
  out.facing = facing;
  out.behind = _p.z > 1;
  return out;
}
function occluded(worldPoint) {
  const o = camera.position, d = _t.subVectors(worldPoint, o);
  const len = d.length();
  d.divideScalar(len);
  const b = o.dot(d), c = o.dot(o) - 1;
  const disc = b * b - c;
  if (disc < 0) return false;
  const t = -b - Math.sqrt(disc);
  return t > 0 && t < len - 1e-3;
}
function setVis(L, on) {
  if (L.on !== on) { L.on = on; L.el.classList.toggle('on', on); }
}
const overlaps = (r, placed) => placed.some((q) => r.x < q.x + q.w && r.x + r.w > q.x && r.y < q.y + q.h && r.y + r.h > q.y);

function updateLabels() {
  globe.updateMatrixWorld();
  const W = innerWidth, H = innerHeight;
  const lvl = lodLevel(camera.position.length() - 1);
  // the page's own panels are obstacles, so map names never hide underneath them
  const placed = OBSTACLES.map((el) => el.getBoundingClientRect())
    .filter((r) => r.width && r.height)
    .map((r) => ({ x: r.left - 4, y: r.top - 4, w: r.width + 8, h: r.height + 8 }));
  const sp = {};
  const forced = new Set([S.from?.id, S.to?.id].filter(Boolean));

  // the course label always goes first, set beside the arc rather than on top of it
  if (arc.visible && arcPts) {
    const n = arcPts.length - 1;
    const mid = arcPts[Math.floor(n / 2)];
    _w.copy(mid).applyMatrix4(globe.matrixWorld);
    if (!occluded(_w)) {
      screenOf(mid, sp);
      const s0 = screenOf(arcPts[Math.floor(n * 0.42)], {}), s1 = screenOf(arcPts[Math.ceil(n * 0.58)], {});
      let nx = -(s1.y - s0.y), ny = s1.x - s0.x;
      const nl = Math.hypot(nx, ny);
      if (nl < 1) { nx = 0; ny = -1; } else { nx /= nl; ny /= nl; }
      if (Math.abs(nx) > 0.35 ? nx < 0 : ny > 0) { nx = -nx; ny = -ny; }   // prefer right, else above
      const w = arcLabel.offsetWidth, h = arcLabel.offsetHeight;
      const reach = Math.abs(nx) * w / 2 + Math.abs(ny) * h / 2 + 12;
      const x = sp.x + nx * reach - w / 2, y = sp.y + ny * reach - h / 2;
      arcLabel.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      arcLabel.classList.add('on');
      placed.push({ x: x - 4, y: y - 4, w: w + 8, h: h + 8 });
    } else arcLabel.classList.remove('on');
  } else arcLabel.classList.remove('on');

  for (const nl of nearLabels) {
    if (!nl.active) { nl.el.classList.remove('on'); continue; }
    _w.copy(nl.pos).applyMatrix4(globe.matrixWorld);
    if (occluded(_w)) { nl.el.classList.remove('on'); continue; }
    screenOf(nl.pos, sp);
    const w = nl.el.offsetWidth, h = nl.el.offsetHeight;
    const r = { x: sp.x - w / 2, y: sp.y - h - 4, w, h };
    if (overlaps(r, placed)) { nl.el.classList.remove('on'); continue; }
    nl.el.style.transform = `translate(${r.x}px, ${r.y}px)`;
    nl.el.classList.add('on');
    placed.push(r);
  }

  for (const pass of [true, false]) {
    for (const L of LABELS) {
      const isForced = forced.has(L.cid) && (L.kind === 'country' || L.kind === 'capital');
      if (isForced !== pass) continue;
      if (!isForced && !gate(L, lvl)) { setVis(L, false); continue; }
      screenOf(L.local, sp);
      if (sp.behind || sp.facing < (L.angle || L.kind === 'ocean' ? 0.38 : 0.16)) { setVis(L, false); continue; }
      let ang = 0;
      if (L.angle) {
        const la = L.lat * DEG, lo = L.lon * DEG, a = L.angle * DEG;
        const east = new THREE.Vector3(-Math.sin(lo), 0, -Math.cos(lo));
        const north = new THREE.Vector3(-Math.sin(la) * Math.cos(lo), Math.cos(la), Math.sin(la) * Math.sin(lo));
        const tip = L.local.clone().addScaledVector(east, Math.cos(a) * 0.02).addScaledVector(north, Math.sin(a) * 0.02);
        const st = screenOf(tip, {});
        ang = Math.atan2(st.y - sp.y, st.x - sp.x);
        if (ang > Math.PI / 2) ang -= Math.PI;
        if (ang < -Math.PI / 2) ang += Math.PI;
      }
      const left = sp.x - L.ax, top = sp.y - L.h / 2;
      const cw = Math.abs(L.w * Math.cos(ang)) + Math.abs(L.h * Math.sin(ang));
      const ch = Math.abs(L.w * Math.sin(ang)) + Math.abs(L.h * Math.cos(ang));
      const cx = left + L.w / 2, cy = top + L.h / 2;
      const r = { x: cx - cw / 2 - 3, y: cy - ch / 2 - 2, w: cw + 6, h: ch + 4 };
      if (r.x > W || r.x + r.w < 0 || r.y > H || r.y + r.h < 0) { setVis(L, false); continue; }
      if (!isForced && overlaps(r, placed)) { setVis(L, false); continue; }
      placed.push(r);
      L.el.style.transform = `translate(${left.toFixed(1)}px, ${top.toFixed(1)}px)` + (ang ? ` rotate(${ang.toFixed(3)}rad)` : '');
      L.el.classList.toggle('sel', isForced);
      setVis(L, true);
    }
  }
}

// ------------------------------------------------------------------ selection
function selectionChanged({ fly = null } = {}) {
  const A = S.from, B = S.to;
  earthUniforms.uSelA.value = A ? A.id : -10;
  earthUniforms.uSelB.value = B ? B.id : -10;
  setOutline(outlineA, A);
  setOutline(outlineB, B);
  placePin(pinA, A);
  placePin(pinB, B);
  updateArc();
  updateNearArcs();
  renderPanel();
  writeHash();
  if (fly === 'from' && A) flyToCountry(A);
  if (fly === 'to' && B) (A && A.capital_ll && B.capital_ll ? flyToPair(A, B) : flyToCountry(B));
  invalidate();
}

function updateArc() {
  const A = S.from, B = S.to;
  const ok = A && B && A.id !== B.id && A.capital_ll && B.capital_ll;
  arc.visible = arcDot.visible = !!ok;
  arcPts = null;
  if (!ok) return;
  const { pts } = arcPoints(A.capital_ll, B.capital_ll);
  arcPts = pts;
  arc.geometry.dispose();
  arc.geometry = new LineGeometry();
  arc.geometry.setPositions(pts.flatMap((p) => [p.x, p.y, p.z]));
  arc.computeLineDistances();
  const km = haversine(A.capital_ll, B.capital_ll);
  arcLabel.innerHTML = `${esc(A.capital)} to ${esc(B.capital)}<b>${fmt(km)} km</b>`;
}

function nearestTo(c, n) {
  if (!c?.capital_ll) return [];
  return WITH_CAP.filter((o) => o.id !== c.id)
    .map((o) => [haversine(c.capital_ll, o.capital_ll), o])
    .sort((x, y) => x[0] - y[0])
    .slice(0, n);
}

function updateNearArcs() {
  for (const a of nearArcs) { globe.remove(a); a.geometry.dispose(); }
  nearArcs.length = 0;
  nearLabels.forEach((l) => { l.active = false; });
  if (!S.near || !S.from) return;
  nearestTo(S.from, 8).forEach(([km, o], i) => {
    const { pts } = arcPoints(S.from.capital_ll, o.capital_ll, 0.6, 64);
    const g = new LineGeometry();
    g.setPositions(pts.flatMap((p) => [p.x, p.y, p.z]));
    const line = new Line2(g, nearMat);
    line.frustumCulled = false;
    globe.add(line);
    nearArcs.push(line);
    const nl = nearLabels[i];
    nl.active = true;
    nl.pos.copy(pts[Math.floor(pts.length / 2)]);
    nl.el.textContent = `${o.capital} ${fmt(km)} km`;
  });
}

function pickCountry(c, leg, fly) {
  if (leg === 'from') S.from = c; else S.to = c;
  (leg === 'from' ? qFrom : qTo).value = c ? c.long : '';
  selectionChanged({ fly: fly ? leg : null });
}

// ------------------------------------------------------------------ camera moves
let anim = null;
function flyTo(dirLocal, dist, dur = 1400) {
  const dir1 = dirLocal.clone().applyQuaternion(globe.quaternion).normalize();
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = true;
  if (reduceMotion) {
    camera.position.copy(dir1).multiplyScalar(dist);
    camera.lookAt(0, 0, 0);
    invalidate();
    return;
  }
  const from = camera.position.clone();
  anim = { t0: performance.now(), dur, d0: from.length(), d1: dist, dir0: from.normalize(), dir1 };
}
function stepAnim(now) {
  const t = Math.min(1, (now - anim.t0) / anim.dur);
  const s = t * t * (3 - 2 * t);
  const ang = anim.dir0.angleTo(anim.dir1);
  const q = new THREE.Quaternion().setFromUnitVectors(anim.dir0, anim.dir1);
  const qs = new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion(), q, s);
  const dir = anim.dir0.clone().applyQuaternion(qs);
  const lift = Math.sin(Math.PI * s) * Math.min(1.1, ang * 0.7);
  camera.position.copy(dir).multiplyScalar(anim.d0 + (anim.d1 - anim.d0) * s + lift);
  camera.lookAt(0, 0, 0);
  if (t >= 1) anim = null;
}
// small windows need the camera further back to show the same stretch of Earth
const fitScale = () => Math.max(1, (homeDistance() - 1) / 2.45);
function flyToCountry(c) {
  const span = Math.sqrt(Math.max(c.area_km2, 1)) / 111;
  flyTo(ll2vec(c.center[0], c.center[1]), 1 + THREE.MathUtils.clamp(0.2 + span * 0.034, 0.3, 2.3) * fitScale());
}
function flyToPair(a, b) {
  const va = ll2vec(a.capital_ll[0], a.capital_ll[1]), vb = ll2vec(b.capital_ll[0], b.capital_ll[1]);
  const mid = va.clone().add(vb);
  if (mid.lengthSq() < 1e-6) mid.copy(ll2vec(0, a.capital_ll[1] + 90));
  const deg = va.angleTo(vb) / DEG;
  flyTo(mid.normalize(), 1 + THREE.MathUtils.clamp(0.35 + deg * 0.021, 0.4, 2.4) * fitScale());
}

// ------------------------------------------------------------------ panel
const qFrom = $('#q-from'), qTo = $('#q-to');

function placeHTML(c) {
  const rows = [
    ['Region', `${c.subregion}, ${c.continent}`],
    ['Population', fmtPop(c.pop)],
    ['Area', `${fmt(c.area_km2)} km²`],
  ];
  const gdp = fmtGdp(c.gdp_musd);
  if (gdp) rows.push(['Economy', `${gdp} GDP`]);
  if (c.type !== 'Sovereign country') rows.push(['Status', `${c.type}, ${c.sovereign}`]);
  rows.push(['Borders', c.neighbours?.length ? c.neighbours.join(', ') : 'No land borders']);
  return `
    <h2><span class="flag">${flag(c.iso2)}</span>${esc(c.long)}</h2>
    ${c.formal && c.formal !== c.long ? `<p class="formal">${esc(c.formal)}</p>` : ''}
    <p class="capital">${c.capital ? `Capital <strong>${esc(c.capital)}</strong>` : 'No capital city'}
      ${c.capital_note ? `<span class="capital-note">${esc(c.capital_note)}</span>` : ''}</p>
    <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl>
    <button type="button" class="fly" data-fly="${c.id}">Show on the globe</button>`;
}

function renderPanel() {
  const A = S.from, B = S.to;
  $('#place-from').innerHTML = A ? placeHTML(A) : '';
  $('#place-to').innerHTML = B ? placeHTML(B) : '';
  const course = $('#course');
  if (A && B && A.capital_ll && B.capital_ll && A.id !== B.id) {
    const km = haversine(A.capital_ll, B.capital_ll);
    const br = bearing(A.capital_ll, B.capital_ll);
    const ctr = haversine(A.center, B.center);
    const share = A.neighbours?.includes(B.long);
    course.classList.add('has-route');
    course.innerHTML = `
      <p class="km">${fmt(km)}<span>km</span></p>
      <p>${fmt(km * 0.621371)} miles, ${fmt(km * 0.539957)} nautical miles</p>
      <p class="sub">Set off from ${esc(A.capital)} heading ${Math.round(br)}°, ${compass(br)}. About ${flightTime(km)} by plane.</p>
      <p class="sub">Between the centres of the two countries: ${fmt(ctr)} km.</p>
      ${share ? `<p class="border-note">${esc(A.name)} and ${esc(B.name)} share a land border.</p>` : ''}`;
  } else if (A && B && A.id === B.id) {
    course.classList.remove('has-route');
    course.innerHTML = '<p class="sub">Choose a different country to measure a distance.</p>';
  } else {
    course.classList.remove('has-route');
    course.innerHTML = '';
  }
  $('#swap').disabled = !(A || B);
  $('#clear').disabled = !(A || B);
  $('#hint').textContent = !A
    ? 'Click any country on the globe, or search for one above.'
    : !B ? 'Click a second country, or search for it, to measure the distance between the two capitals.'
      : 'Click another country to start a new route. Shift-click changes only the destination.';

  const nearby = $('#nearby');
  nearby.hidden = !A?.capital_ll;
  if (A?.capital_ll) {
    $('#nearby-title').textContent = `Closest capitals to ${A.capital}`;
    $('#nearby-list').innerHTML = nearestTo(A, 8).map(([km, o]) =>
      `<li><button type="button" data-to="${o.id}"><span>${esc(o.capital)}, ${esc(o.name)}</span><span class="d">${fmt(km)} km</span></button></li>`).join('');
  }
  layoutViewOffset();
}

$('#route').addEventListener('click', (e) => {
  const fly = e.target.closest('[data-fly]');
  if (fly) flyToCountry(BY_ID.get(+fly.dataset.fly));
  const to = e.target.closest('[data-to]');
  if (to) pickCountry(BY_ID.get(+to.dataset.to), 'to', true);
});
$('#swap').addEventListener('click', () => {
  [S.from, S.to] = [S.to, S.from];
  qFrom.value = S.from?.long ?? '';
  qTo.value = S.to?.long ?? '';
  selectionChanged();
});
$('#clear').addEventListener('click', () => {
  S.from = S.to = null;
  qFrom.value = qTo.value = '';
  selectionChanged();
});
$('#near-arcs').addEventListener('change', (e) => { S.near = e.target.checked; updateNearArcs(); invalidate(); });

// search boxes
function setupSearch(input, list, leg) {
  let items = [], active = -1;
  const close = () => { list.hidden = true; input.setAttribute('aria-expanded', 'false'); input.removeAttribute('aria-activedescendant'); active = -1; };
  const choose = (c) => { close(); pickCountry(c, leg, true); input.blur(); };
  const render = () => {
    list.innerHTML = items.map((c, i) => `<li id="${list.id}-${i}" role="option" aria-selected="${i === active}" data-i="${i}">
      <span>${flag(c.iso2)} ${esc(c.long)}</span><small>${esc(c.capital || '')}</small></li>`).join('');
    list.hidden = !items.length;
    input.setAttribute('aria-expanded', String(!!items.length));
    if (active >= 0) input.setAttribute('aria-activedescendant', `${list.id}-${active}`);
  };
  input.addEventListener('input', () => {
    const q = norm(input.value.trim());
    if (!q) { items = []; render(); return; }
    const scored = [];
    for (const c of D.countries) {
      const n = norm(c.long), s = norm(c.name), cap = norm(c.capital);
      let score = -1;
      if (n.startsWith(q) || s.startsWith(q)) score = 0;
      else if (cap.startsWith(q)) score = 1;
      else if (n.includes(q) || s.includes(q) || c.a3.toLowerCase() === q) score = 2;
      else if (cap.includes(q)) score = 3;
      if (score >= 0) scored.push([score, c]);
    }
    scored.sort((a, b) => a[0] - b[0] || a[1].long.localeCompare(b[1].long));
    items = scored.slice(0, 8).map((x) => x[1]);
    active = items.length ? 0 : -1;
    render();
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' && items.length) { active = (active + 1) % items.length; render(); e.preventDefault(); }
    else if (e.key === 'ArrowUp' && items.length) { active = (active - 1 + items.length) % items.length; render(); e.preventDefault(); }
    else if (e.key === 'Enter' && items[active]) { choose(items[active]); e.preventDefault(); }
    else if (e.key === 'Escape') { close(); input.value = (leg === 'from' ? S.from : S.to)?.long ?? ''; input.blur(); }
  });
  list.addEventListener('mousedown', (e) => {
    const li = e.target.closest('li');
    if (li) { e.preventDefault(); choose(items[+li.dataset.i]); }
  });
  input.addEventListener('blur', () => setTimeout(() => {
    close();
    input.value = (leg === 'from' ? S.from : S.to)?.long ?? '';
  }, 120));
  input.addEventListener('focus', () => input.select());
}

// map style + layers
const STYLE_LINES = {
  satellite: { border: [0xffffff, 0.55], coast: false },
  political: { border: [0x3b342d, 0.7], coast: [0x2f5373, 0.55] },
  terrain: { border: [0x2a2622, 0.6], coast: [0x16324d, 0.5] },
};
function applyStyle(style) {
  S.style = style;
  document.body.className = `style-${style}`;
  earthUniforms.uPol.value = style === 'political' ? 1 : 0;
  earthUniforms.uTer.value = style === 'terrain' ? 1 : 0;
  const st = STYLE_LINES[style];
  borderMat.color.setHex(st.border[0]);
  borderMat.opacity = st.border[1];
  if (st.coast) { coastMat.color.setHex(st.coast[0]); coastMat.opacity = st.coast[1]; }
  document.querySelectorAll('.seg button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.style === style)));
  applyLayers();
}
function applyLayers() {
  borders.visible = S.layers.borders;
  coasts.visible = S.layers.borders && !!STYLE_LINES[S.style].coast;
  earthUniforms.uGrid.value = S.layers.grid ? 1 : 0;
  earthUniforms.uAtmo.value = S.layers.atmosphere ? 1 : 0;
  atmo.visible = S.layers.atmosphere;
  invalidate();
}
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => applyStyle(b.dataset.style)));
document.querySelectorAll('[data-layer]').forEach((i) => i.addEventListener('change', () => {
  S.layers[i.dataset.layer] = i.checked;
  applyLayers();
}));
const layersBtn = $('#layers-btn'), layersBox = $('#layers');
layersBtn.addEventListener('click', () => {
  const open = layersBox.hidden;
  layersBox.hidden = !open;
  layersBtn.setAttribute('aria-expanded', String(open));
});
document.addEventListener('pointerdown', (e) => {
  if (!layersBox.hidden && !e.target.closest('.instruments')) {
    layersBox.hidden = true;
    layersBtn.setAttribute('aria-expanded', 'false');
  }
});
$('#home-btn').addEventListener('click', () => flyTo(ll2vec(22, 18), homeDistance()));
$('#spin').addEventListener('change', (e) => { S.spin = e.target.checked; invalidate(); });

let exagPending = false;
$('#exag').addEventListener('input', (e) => {
  S.exag = +e.target.value;
  $('#exag-out').textContent = `${S.exag}×`;
  earthUniforms.uExag.value = exagK();
  if (!exagPending) {
    exagPending = true;
    requestAnimationFrame(() => {
      exagPending = false;
      rebuildBorders();
      placeLabelAnchors();
      setOutline(outlineA, S.from);
      setOutline(outlineB, S.to);
      placePin(pinA, S.from);
      placePin(pinB, S.to);
      updateArc();
      updateNearArcs();
      invalidate();
    });
  }
  invalidate();
});

// ------------------------------------------------------------------ pointer: hover + click
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const inv = new THREE.Matrix4();
function latLonAt(cx, cy) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  inv.copy(globe.matrixWorld).invert();
  const o = raycaster.ray.origin.clone().applyMatrix4(inv);
  const d = raycaster.ray.direction.clone().transformDirection(inv);
  const rr = 1.002, b = o.dot(d), c = o.dot(o) - rr * rr, disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  if (t < 0) return null;
  return vec2ll(o.addScaledVector(d, t));
}

const tip = $('#tip');
let pending = null, down = null;
function hoverAt(x, y) {
  const ll = latLonAt(x, y);
  let html = null, hid = -10;
  if (ll) {
    const c = countryAt(ll[0], ll[1]);
    if (c) {
      hid = c.id;
      html = `<strong>${flag(c.iso2)} ${esc(c.long)}</strong><span>${c.capital ? `Capital ${esc(c.capital)}` : esc(c.type)}</span>`;
    } else {
      html = `<strong>${esc(waterNameAt(ll[0], ll[1]))}</strong>`;
    }
  }
  canvas.classList.toggle('over-land', hid > 0);
  if (earthUniforms.uHover.value !== hid) { earthUniforms.uHover.value = hid; invalidate(); }
  if (html && matchMedia('(hover: hover)').matches) {
    tip.innerHTML = html;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    const tx = x + 16 + tw > innerWidth ? x - tw - 12 : x + 16;
    tip.style.transform = `translate(${tx}px, ${y + 16}px)`;
  } else tip.hidden = true;
}
canvas.addEventListener('pointermove', (e) => {
  if (e.buttons) { tip.hidden = true; return; }
  if (!pending) requestAnimationFrame(() => { const p = pending; pending = null; if (p) hoverAt(p.x, p.y); });
  pending = { x: e.clientX, y: e.clientY };
});
canvas.addEventListener('pointerleave', () => {
  tip.hidden = true;
  earthUniforms.uHover.value = -10;
  invalidate();
});
canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; tip.hidden = true; });
canvas.addEventListener('pointerup', (e) => {
  if (!down) return;
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
  const quick = performance.now() - down.t < 650;
  down = null;
  if (moved > 6 || !quick) return;
  const ll = latLonAt(e.clientX, e.clientY);
  const c = ll && countryAt(ll[0], ll[1]);
  if (!c) return;
  if (e.shiftKey) pickCountry(c, 'to', false);
  else if (!S.from) pickCountry(c, 'from', false);
  else if (!S.to && c.id !== S.from.id) pickCountry(c, 'to', false);
  else { S.to = null; qTo.value = ''; pickCountry(c, 'from', false); }
});

document.addEventListener('keydown', (e) => {
  if (e.target.closest('input')) return;
  if (e.key === '/') { qFrom.focus(); e.preventDefault(); }
  else if (e.key === 'm' || e.key === 'M') {
    const order = ['satellite', 'political', 'terrain'];
    applyStyle(order[(order.indexOf(S.style) + 1) % 3]);
  }
});

// ------------------------------------------------------------------ url hash: #from=NPL&to=JPN
function writeHash() {
  const p = new URLSearchParams();
  if (S.from) p.set('from', S.from.a3);
  if (S.to) p.set('to', S.to.a3);
  const h = p.toString();
  history.replaceState(null, '', h ? `#${h}` : location.pathname + location.search);
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  S.from = BY_A3.get(p.get('from')) || null;
  S.to = BY_A3.get(p.get('to')) || null;
  qFrom.value = S.from?.long ?? '';
  qTo.value = S.to?.long ?? '';
}

// ------------------------------------------------------------------ layout, light, loop
function layoutViewOffset() {
  const W = innerWidth, H = innerHeight;
  const { dx, dy } = freeArea();
  camera.setViewOffset(W, H, dx, dy, W, H);
  camera.updateProjectionMatrix();
  invalidate();
}
function onResize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  for (const m of lineMats) m.resolution.set(innerWidth, innerHeight);
  layoutViewOffset();
}
addEventListener('resize', onResize);
new ResizeObserver(() => layoutViewOffset()).observe($('#route'));

let needsRender = true, labelsDirty = true;
function invalidate() { needsRender = true; labelsDirty = true; }

const _right = new THREE.Vector3(), _up = new THREE.Vector3();
function updateLight() {
  camera.matrixWorld.extractBasis(_right, _up, _t);
  const L = camera.position.clone().normalize().multiplyScalar(1.0).addScaledVector(_up, 0.55).addScaledVector(_right, -0.5);
  earthUniforms.uLight.value.copy(L.normalize());
}

let last = performance.now();
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  let active = false;
  if (S.spin && !down) { globe.rotation.y += dt * 0.1; active = true; }
  if (anim) { stepAnim(now); active = true; } else if (controls.update()) active = true;
  const alt = camera.position.length() - 1;
  controls.rotateSpeed = THREE.MathUtils.clamp(alt * 0.42, 0.04, 0.9);
  const s = THREE.MathUtils.clamp(alt / 2.3, 0.08, 1.2);
  pinA.scale.setScalar(s);
  pinB.scale.setScalar(s);
  arcDot.scale.setScalar(s);
  if (arcDot.visible && arcPts && !reduceMotion) {
    const t = (now / 2600) % 1;
    const f = t * (arcPts.length - 1), i = Math.floor(f);
    arcDot.position.lerpVectors(arcPts[i], arcPts[Math.min(i + 1, arcPts.length - 1)], f - i);
    active = true;
  } else if (arcDot.visible && arcPts) arcDot.position.copy(arcPts[Math.floor(arcPts.length / 2)]);
  if (active) labelsDirty = true;
  if (!active && !needsRender && !labelsDirty) return;
  updateLight();
  if (labelsDirty) { updateLabels(); labelsDirty = false; }
  renderer.render(scene, camera);
  needsRender = false;
}

// ------------------------------------------------------------------ boot
async function boot() {
  const loader = new THREE.TextureLoader();
  const tex = (url, { nearest = false } = {}) => new Promise((res, rej) => loader.load(url, (t) => {
    t.colorSpace = THREE.NoColorSpace;
    t.wrapS = THREE.RepeatWrapping;
    t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    if (nearest) { t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; }
    res(t);
  }, undefined, rej));

  const [data, sat, pol, ids, topo, land] = await Promise.all([
    fetch('assets/globe.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
    tex('assets/earth-blue-marble.jpg'), tex('assets/political.png'),
    tex('assets/ids.png', { nearest: true }), tex('assets/earth-topology.png'), tex('assets/landmask.png'),
  ]);
  D = data;
  BY_ID = new Map(D.countries.map((c) => [c.id, c]));
  BY_A3 = new Map(D.countries.map((c) => [c.a3, c]));
  WITH_CAP = D.countries.filter((c) => c.capital_ll);
  TOPO = pixelsOf(topo.image);
  IDS = pixelsOf(ids.image);
  Object.assign(earthUniforms, {
    satTex: { value: sat }, polTex: { value: pol }, idsTex: { value: ids }, topoTex: { value: topo }, landTex: { value: land },
  });

  const earth = new THREE.Mesh(
    new THREE.SphereGeometry(1, 768, 384),
    new THREE.ShaderMaterial({ uniforms: earthUniforms, vertexShader: earthVert, fragmentShader: earthFrag }),
  );
  globe.add(earth);

  classifyOutlines();
  rebuildBorders();
  buildLabels();
  setupSearch(qFrom, $('#list-from'), 'from');
  setupSearch(qTo, $('#list-to'), 'to');
  readHash();
  applyStyle('satellite');
  onResize();
  await document.fonts.ready;
  measureLabels();
  selectionChanged();
  if (S.from && S.to) flyToPair(S.from, S.to);
  else if (S.from) flyToCountry(S.from);
  const loading = $('#loading');
  loading.classList.add('done');
  setTimeout(() => { loading.hidden = true; }, 700);
  requestAnimationFrame(loop);
}

boot().catch((err) => {
  console.error(err);
  const l = $('#loading');
  l.textContent = 'The map data didn’t load. Check your connection, then reload the page.';
  l.classList.add('error');
});

// handy for debugging from the console
window.greatCircle = { S, pickCountry: (name, leg = 'from') => pickCountry(D.countries.find((c) => c.long === name || c.name === name), leg, true), applyStyle };
