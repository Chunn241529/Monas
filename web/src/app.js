// monas web · one fixed canvas, hero → models stage on scroll
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const MODELS = [
  { id: 'gemma-3-4b', tag: 'Đa phương thức', role: 'Chat · Hình ảnh · Video',
    repo: 'ggml-org/gemma-3-4b-it-GGUF', quant: 'Q4_K_M · kèm mmproj',
    desc: 'Một model lo cả chat, ảnh và video. Kèm mmproj để đọc ảnh; định lượng Q4_K_M nhẹ máy.' },
  { id: 'lfm3-omni', tag: 'Chat', role: 'Chat nhanh 2B',
    repo: 'LiquidAI/LFM3-Omni-2B-GGUF', quant: 'F16 · 3.47 GB',
    desc: 'Model 2B ưu tiên tốc độ phản hồi. Bản F16 3.47 GB.' },
  { id: 'whisper-small', tag: 'Giọng nói', role: 'Giọng nói → Chữ (STT)',
    repo: 'Systran/faster-whisper-small', quant: 'Biến thể nhẹ: whisper-base',
    desc: 'Chuyển giọng nói thành chữ bằng faster-whisper. Có biến thể nhẹ whisper-base.' },
  { id: 'voice-vi', tag: 'Giọng nói', role: 'Chữ → Giọng nói tiếng Việt (TTS Piper)',
    repo: 'rhasspy/piper-voices', quant: 'Piper · tiếng Việt',
    desc: 'Giọng đọc tiếng Việt bằng Piper, chạy tại chỗ.' },
  { id: 'voice-en', tag: 'Giọng nói', role: 'Chữ → Giọng nói tiếng Anh (TTS Piper)',
    repo: 'rhasspy/piper-voices', quant: 'Piper · tiếng Anh',
    desc: 'Giọng đọc tiếng Anh bằng Piper, cùng họ với voice-vi.' },
  { id: 'qwen3-embed', tag: 'RAG', role: 'Tìm kiếm ngữ nghĩa cho RAG',
    repo: 'Qwen/Qwen3-Embedding-0.6B-GGUF', quant: 'Q8_0',
    desc: 'Embedding 0.6B định lượng Q8_0 cho tìm kiếm ngữ nghĩa trong RAG.' },
];

const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;

const damp = (a, b, l, dt) => a + (b - a) * (1 - Math.exp(-l * Math.min(dt, 0.1)));

// ---------- three ----------
const $ = (s) => document.querySelector(s);
const host = $('#app');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d0f);
const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.1, 60);
camera.position.set(0, 0, 5.0); // straight pitch: y=0 points project at frame centre exactly

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.06).texture;

const hemi = new THREE.HemisphereLight(0x2a3641, 0x0a0c0e, 0.7);
const key = new THREE.DirectionalLight(0xffe2b8, 1.35); key.position.set(2.6, 3.2, 4.2);
const fill = new THREE.DirectionalLight(0x9fb4c8, 0.4); fill.position.set(-3.2, 1.2, 2.4);
const rim = new THREE.DirectionalLight(0xf2b441, 0.5); rim.position.set(-1.4, 2.2, -3.4);
scene.add(hemi, key, key.target, fill, rim);

// backdrop glow (lifts the void so the vignette is not the only background)
function glowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d');
  const rad = g.createRadialGradient(128, 128, 8, 128, 128, 128);
  rad.addColorStop(0, 'rgba(242,180,65,0.16)');
  rad.addColorStop(0.45, 'rgba(242,180,65,0.05)');
  rad.addColorStop(1, 'rgba(242,180,65,0)');
  g.fillStyle = rad; g.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}
const glow = new THREE.Mesh(new THREE.PlaneGeometry(11, 8),
  new THREE.MeshBasicMaterial({ map: glowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
glow.position.set(0, 0.1, -3.2);
scene.add(glow);

// dust
const dustN = 90, dpos = new Float32Array(dustN * 3);
for (let i = 0; i < dustN; i++) {
  dpos[i * 3] = (Math.random() - 0.5) * 9;
  dpos[i * 3 + 1] = (Math.random() - 0.5) * 5;
  dpos[i * 3 + 2] = -4 + Math.random() * 3.2;
}
const dustGeo = new THREE.BufferGeometry();
dustGeo.setAttribute('position', new THREE.BufferAttribute(dpos, 3));
const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
  color: 0xf2b441, size: 0.018, transparent: true, opacity: 0.28,
  blending: THREE.AdditiveBlending, depthWrite: false,
}));
scene.add(dust);

// ---------- post ----------
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.45, 0.55, 0.86);
composer.addPass(bloom);
composer.addPass(new OutputPass());
const grade = new ShaderPass({
  uniforms: {
    tDiffuse: { value: null }, uTime: { value: 0 }, uVig: { value: 0.62 },
    uGrain: { value: 0.045 }, uCA: { value: 0.0016 },
  },
  vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse; uniform float uTime, uVig, uGrain, uCA;
    varying vec2 vUv;
    float rnd(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)))*43758.5453); }
    void main(){
      vec2 d = vUv - 0.5;
      vec2 off = d * uCA;
      vec3 col;
      col.r = texture2D(tDiffuse, vUv + off).r;
      col.g = texture2D(tDiffuse, vUv).g;
      col.b = texture2D(tDiffuse, vUv - off).b;
      float r2 = dot(d, d);
      float vig = smoothstep(1.25, 0.30, r2 * 1.7);
      col *= mix(1.0 - uVig, 1.0, vig);
      col += (rnd(vUv * (uTime + 1.0)) - 0.5) * uGrain;
      gl_FragColor = vec4(col, 1.0);
    }`,
});
grade.renderToScreen = true;
composer.addPass(grade);

// ---------- state ----------
const state = { fps: 0 };
window.APP = { THREE, scene, camera, renderer, state };

function fitRoot() {
  camera.aspect = innerWidth / Math.max(1, innerHeight);
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
  bloom.setSize(innerWidth, innerHeight);
}
fitRoot();

const ndc = new THREE.Vector2(0, 0);
addEventListener('pointermove', (e) => {
  ndc.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
});
addEventListener('resize', fitRoot);

// content reveal
const io = new IntersectionObserver((es) => es.forEach((en) => {
  if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); }
}), { threshold: 0.18 });
document.querySelectorAll('.reveal').forEach((el) => io.observe(el));

// ---------- loop ----------
let last = performance.now(), fpsAcc = 0, fpsN = 0;

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  const t = now / 1000;
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) { state.fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0; }

  // atmosphere: drift nhẹ, parallax theo chuột, không gắn với scroll
  if (!RM) {
    dust.rotation.y = t * 0.014;
    dust.position.y = Math.sin(t * 0.22) * 0.08;
    grade.uniforms.uTime.value = t;
    camera.position.x = damp(camera.position.x, ndc.x * 0.1, 2.2, dt);
    camera.position.y = damp(camera.position.y, ndc.y * 0.06, 2.2, dt);
  }

  composer.render();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---------- model library (DOM-first explore surface) ----------
const CATS = ['Tất cả', 'Chat', 'Hình ảnh', 'Nhúng', 'Giọng nói', 'Khác'];
const CAT_CLS = { 'Chat': 'cat-chat', 'Hình ảnh': 'cat-hinhanh', 'Nhúng': 'cat-nhung', 'Giọng nói': 'cat-giongnoi', 'Khác': 'cat-khac' };
const PAGE = 30;
const fold = (s) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
const fmtC = new Intl.NumberFormat('vi-VN', { notation: 'compact' });
const fmtSize = (b) => !b ? 'chưa rõ' : b >= 1e9 ? (b / 1e9).toFixed(1).replace('.', ',') + ' GB' : Math.round(b / 1e6) + ' MB';
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const lib = { data: null, view: [], page: 1, q: '', cat: 'Tất cả', sort: 'downloads', lastCopy: null };
window.APP.lib = lib;

// featured strip: the six built-in aliases (zero-setup picks)
$('#feat-strip').innerHTML = MODELS.map((m) =>
  `<div class="feat-card"><span class="fname">${esc(m.id)}</span>` +
  `<span class="frole">${esc(m.role)}</span>` +
  `<button type="button" class="fcmd cmd-target" data-cmd="mn pull ${esc(m.id)}">mn pull ${esc(m.id)}</button></div>`).join('');

$('#lib-chips').innerHTML = CATS.map((c) =>
  `<button type="button" class="chip" data-cat="${esc(c)}" aria-pressed="${c === 'Tất cả'}">${esc(c)}</button>`).join('');

function libRender() {
  const rows = lib.view.slice(0, lib.page * PAGE);
  $('#lib-rows').innerHTML = rows.map((m) => {
    const cmd = 'mn pull ' + m.id + (m.quant ? ':' + m.quant : '');
    return `<div class="lib-row" role="button" tabindex="0" aria-pressed="false" data-id="${esc(m.id)}">` +
      `<div><div class="lname"><span class="cat-badge ${CAT_CLS[m.category] || 'cat-khac'}">${esc(m.category)}</span>${esc(m.id)}${m.featured ? '<span class="feat-star" title="Model nổi bật">★</span>' : ''}</div>` +
      `<div class="lmeta">${esc(m.author)} · ${esc(m.desc)} · kho ${fmtSize(m.totalBytes)}</div></div>` +
      `<div class="lstats"><span class="s-dl">${fmtC.format(m.downloads)} lượt tải</span>` +
      `<span>${m.quant ? esc(m.quant) + ' · ' + fmtSize(m.quantBytes) : fmtSize(m.totalBytes)}</span>` +
      `<span>${m.quants.length} định lượng</span></div>` +
      `<button type="button" class="cmd-btn cmd-target" data-cmd="${esc(cmd)}">${esc(cmd)}</button></div>`;
  }).join('');
  const total = lib.data.count;
  $('#lib-count').innerHTML = lib.q || lib.cat !== 'Tất cả'
    ? `${lib.view.length} / ${total} model khớp bộ lọc`
    : `${total} model GGUF · tải ${fmtC.format(lib.data.models.reduce((s, m) => s + m.downloads, 0))} lượt`;
  $('#lib-empty').hidden = lib.view.length > 0;
  $('#lib-more').hidden = rows.length >= lib.view.length;
  $('#lib-more').textContent = `Xem thêm (${lib.view.length - rows.length})`;
}

function libApply() {
  const q = fold(lib.q.trim());
  lib.view = lib.data.models.filter((m) =>
    (lib.cat === 'Tất cả' || m.category === lib.cat) &&
    (!q || fold(m.id + ' ' + m.author + ' ' + m.desc).includes(q)));
  if (lib.sort === 'new') lib.view.sort((a, b) => (b.lastModified || '').localeCompare(a.lastModified || ''));
  else if (lib.sort === 'name') lib.view.sort((a, b) => a.id.localeCompare(b.id, 'en'));
  else lib.view.sort((a, b) => b.downloads - a.downloads);
  lib.page = 1;
  libRender();
}

async function copyCmd(btn) {
  const cmd = btn.dataset.cmd;
  lib.lastCopy = cmd;
  try { await navigator.clipboard.writeText(cmd); } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = cmd; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); } catch (_) { /* clipboard blocked; selection state still shows the command */ }
    ta.remove();
  }
  btn.classList.add('copied');
  const old = btn.textContent;
  btn.textContent = 'Đã sao chép';
  clearTimeout(btn._t);
  btn._t = setTimeout(() => { btn.classList.remove('copied'); btn.textContent = old; }, 1400);
}

document.addEventListener('click', (e) => {
  const cmd = e.target.closest('.cmd-target');
  if (cmd) { copyCmd(cmd); return; }
  const row = e.target.closest('.lib-row');
  if (row) row.setAttribute('aria-pressed', row.getAttribute('aria-pressed') === 'true' ? 'false' : 'true');
});
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  const row = e.target.closest && e.target.closest('.lib-row');
  if (row) { e.preventDefault(); row.setAttribute('aria-pressed', row.getAttribute('aria-pressed') === 'true' ? 'false' : 'true'); }
});

$('#lib-q').addEventListener('input', (e) => { lib.q = e.target.value; libApply(); });
$('#lib-sort').addEventListener('change', (e) => { lib.sort = e.target.value; libApply(); });
$('#lib-chips').addEventListener('click', (e) => {
  const chip = e.target.closest('.chip'); if (!chip) return;
  lib.cat = chip.dataset.cat;
  $('#lib-chips').querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', String(c === chip)));
  libApply();
});
$('#lib-more').addEventListener('click', () => { lib.page++; libRender(); });
// infinite scroll: tự nạp thêm khi nút "Xem thêm" vào khung nhìn
const moreIO = new IntersectionObserver((es) => {
  if (es[0].isIntersecting && !$('#lib-more').hidden) { lib.page++; libRender(); }
});
moreIO.observe($('#lib-more'));
$('#lib-clear').addEventListener('click', () => {
  lib.q = ''; lib.cat = 'Tất cả'; $('#lib-q').value = '';
  $('#lib-chips').querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.cat === 'Tất cả')));
  libApply();
});

fetch('data.json')
  .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
  .then((d) => { lib.data = d; libApply(); })
  .catch(() => { $('#lib-count').textContent = 'Không tải được danh sách model.'; });
