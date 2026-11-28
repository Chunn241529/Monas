// check-data.mjs · self-check for data.json invariants (run: node check-data.mjs)
import { readFileSync } from 'node:fs';
const d = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const CATS = new Set(['Chat', 'Hình ảnh', 'Nhúng', 'Giọng nói', 'Khác']);
const errs = [];
if (d.count !== d.models.length) errs.push(`count ${d.count} != models.length ${d.models.length}`);
if (!d.fetched) errs.push('missing fetched date');
for (const m of d.models) {
  if (!m.id || !m.author) errs.push(`${m.id}: missing id/author`);
  if (!CATS.has(m.category)) errs.push(`${m.id}: bad category ${m.category}`);
  if (m.quant && !m.quants.includes(m.quant)) errs.push(`${m.id}: quant ${m.quant} not in quants`);
  if (m.quantBytes > m.totalBytes + 1) errs.push(`${m.id}: quantBytes > totalBytes`);
  if (m.desc.includes('\u2014')) errs.push(`${m.id}: em dash in desc`);
}
if (!d.models.some((m) => m.category === 'Nhúng')) errs.push('no Nhúng models');
if (!d.models.some((m) => m.category === 'Giọng nói')) errs.push('no Giọng nói models');
if (errs.length) { console.error('FAIL\n' + errs.join('\n')); process.exit(1); }
console.log(`OK ${d.models.length} models · fetched ${d.fetched} · categories ${[...new Set(d.models.map((m) => m.category))].join(', ')}`);
