// build-data.mjs · freeze real HuggingFace GGUF model data into data.json
// run: node build-data.mjs   (network required; reproducible: same queries, same fields)
import { writeFileSync } from 'node:fs';

const FETCH_DATE = new Date().toISOString().slice(0, 10);
const API = 'https://huggingface.co/api/models';
const QUERIES = [
  'filter=gguf&sort=downloads&direction=-1&limit=1000',
  'filter=gguf&sort=trendingScore&direction=-1&limit=500',
  'filter=gguf&sort=lastModified&direction=-1&limit=500',
  'filter=gguf&filter=feature-extraction&sort=downloads&direction=-1&limit=200',
  'filter=gguf&filter=sentence-similarity&sort=downloads&direction=-1&limit=200',
  'filter=gguf&filter=automatic-speech-recognition&sort=downloads&direction=-1&limit=200',
  'filter=gguf&filter=text-to-speech&sort=downloads&direction=-1&limit=200',
  'filter=gguf&filter=image-text-to-text&sort=downloads&direction=-1&limit=300',
  'filter=gguf&filter=text-generation&sort=downloads&direction=-1&limit=500',
];
const CAP = 1000;
const FEATURED_RE = /gemma|qwen|llama|mistral|mixtral|phi[-_]|deepseek|whisper/i;
const QUANT_RE = /(UD-[A-Z0-9]+-[A-Z0-9_]+|IQ\d+[A-Z0-9_]*|TQ\d+_[01]|NVFP4|Q\d+(?:_[A-Z0-9]+){0,2}|BF16|F16|F32)/i;
const PREFER = ['Q4_K_M', 'Q4_K_XL', 'Q4_K_S', 'Q5_K_M', 'Q4_0', 'Q5_K_S', 'Q6_K', 'Q5_0', 'Q8_0', 'Q3_K_M', 'IQ4_XS', 'Q2_K', 'BF16', 'F16'];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function getJSON(url, tries = 5) {
  for (let a = 1; a <= tries; a++) {
    try {
      const r = await fetch(url, { headers: { accept: 'application/json' } });
      if (r.ok) return r.json();
      if (r.status === 429 || r.status >= 500) { await sleep(2000 * a); continue; }
      throw new Error('HTTP ' + r.status);
    } catch (e) {
      if (a === tries) throw e;
      await sleep(1500 * a);
    }
  }
}

function categoryOf(m) {
  const t = new Set([...(m.tags || []), m.pipeline_tag].filter(Boolean).map((s) => s.toLowerCase()));
  const hit = (...ks) => ks.some((k) => t.has(k));
  if (hit('image-text-to-text', 'image-to-text', 'image-classification', 'visual-question-answering', 'object-detection', 'image-segmentation', 'depth-estimation', 'image-to-image', 'text-to-image', 'image-to-video', 'text-to-image')) return 'Hình ảnh';
  if (hit('automatic-speech-recognition', 'text-to-speech', 'text-to-audio', 'audio-to-audio', 'audio-classification', 'voice-activity-detection', 'voice-conversion', 'speaker-diarization', 'audio-text-to-text')) return 'Giọng nói';
  if (hit('feature-extraction', 'sentence-similarity', 'sentence-splitters')) return 'Nhúng';
  if (hit('text-generation', 'text2text-generation', 'question-answering', 'summarization', 'translation', 'conversational', 'fill-mask')) return 'Chat';
  return 'Khác';
}

const PT_LABEL = {
  'image-text-to-text': 'Đa phương thức', 'text-generation': 'Tạo văn bản', 'image-to-text': 'Mô tả ảnh',
  'text-to-speech': 'Đọc chữ thành giọng nói', 'automatic-speech-recognition': 'Nhận dạng giọng nói',
  'text-to-image': 'Tạo ảnh', 'feature-extraction': 'Trích đặc trưng', 'sentence-similarity': 'Đo độ tương đồng câu',
  'text-to-audio': 'Tạo âm thanh', 'audio-to-audio': 'Xử lý âm thanh', 'any-to-any': 'Đa phương thức',
  'image-text-to-video': 'Tạo video', 'image-to-video': 'Tạo video', 'image-to-image': 'Xử lý ảnh',
};
function descOf(m) {
  const tags = (m.tags || []).filter((t) =>
    !/^(gguf|quantized|transformers|safetensors|ggml|region:|license:|base_model)/i.test(t)).slice(0, 3);
  const head = PT_LABEL[m.pipeline_tag] || 'Model GGUF';
  return tags.length ? `${head} · nhãn: ${tags.join(', ')}` : head;
}

async function treeSizes(id) {
  // 1 request/model: siblings kèm size (blobs=true) — nhẹ hơn tree đệ quy, có retry trong getJSON
  const m = await getJSON(`${API}/${id}?blobs=true`);
  return (m.siblings || [])
    .filter((s) => s.rfilename)
    .map((s) => ({ path: s.rfilename, size: s.size || (s.lfs && s.lfs.size) || 0 }));
}

async function pool(jobs, n, fn) {
  const res = new Array(jobs.length);
  let i = 0;
  await Promise.all(Array.from({ length: n }, async () => {
    while (i < jobs.length) { const k = i++; res[k] = await fn(jobs[k], k); }
  }));
  return res;
}

// 1. list queries, merge, dedupe, sort by downloads
const lists = await pool(QUERIES, QUERIES.length, (q) => getJSON(`${API}?${q}`));
const byId = new Map();
for (const list of lists) for (const m of list) if (!byId.has(m.id)) byId.set(m.id, m);
const picked = [...byId.values()].sort((a, b) => (b.downloads || 0) - (a.downloads || 0)).slice(0, CAP);
console.log('merged models:', picked.length);

// 2. per-model file listing (blobs=true) for real sizes + quant variants
const models = await pool(picked, 3, async (m) => {
  await sleep(150); // nới rate limit HF
  let files = [];
  try { files = await treeSizes(m.id); } catch (e) { console.log('files failed', m.id, e.message); }
  const gguf = files.filter((f) => f.path.toLowerCase().endsWith('.gguf'));
  const totalBytes = gguf.reduce((s, f) => s + f.size, 0);
  const qmap = new Map();
  for (const f of gguf) {
    const mm = QUANT_RE.exec(f.path.split('/').pop());
    if (!mm) continue;
    const q = mm[1].toUpperCase();
    qmap.set(q, (qmap.get(q) || 0) + f.size);
  }
  const quants = [...qmap.keys()].sort();
  const quant = PREFER.find((q) => qmap.has(q)) || quants[0] || null;
  return {
    id: m.id,
    author: m.author || (m.id.split('/')[0]),
    category: categoryOf(m),
    desc: descOf(m),
    downloads: m.downloads || 0,
    likes: m.likes || 0,
    lastModified: m.lastModified || null,
    totalBytes,
    quants,
    quant,
    quantBytes: quant ? qmap.get(quant) : 0,
    featured: FEATURED_RE.test(m.id),
  };
});
models.sort((a, b) => b.downloads - a.downloads);
const data = { source: 'https://huggingface.co', fetched: FETCH_DATE, count: models.length, models };
writeFileSync(new URL('./data.json', import.meta.url), JSON.stringify(data, null, 1));
console.log('data.json written ·', models.length, 'models ·', FETCH_DATE);
console.log('categories:', JSON.stringify(models.reduce((a, m) => ((a[m.category] = (a[m.category] || 0) + 1), a), {})));
