// Parity of the browser package with the Python pipeline, in Node on the WASM backend (single thread).
// Usage: node test/parity.mjs --model ../artifacts/onnx/mayaz_int8.onnx --fixtures ../runs/web_fixtures/32m_int8.json
// Pass: token ids, positions, segments and option boundaries identical; argmax identical; max |dp| < 1e-4
// (softmax at T = 1 of the raw logits). Prints per-item latency and the process RSS.
import { readFileSync } from "node:fs";
import { MayaZ, softmax } from "../src/mayaz.js";

const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const fixtures = JSON.parse(readFileSync(arg("fixtures"), "utf8")).items;
const tokenizer = JSON.parse(readFileSync(new URL("../../src/mayaz/assets/tokenizer.json", import.meta.url), "utf8"));
const temperatures = { global: 1, by_bucket: {}, by_key: {} };
const m = await MayaZ.load({ model: readFileSync(arg("model")), tokenizer, temperatures });

const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
let tokFail = 0;
let argFail = 0;
let maxDp = 0;
const ms = [];
for (const f of fixtures) {
  const t0 = performance.now();
  const { logits, rendered: r } = await m.logits(f.item);
  ms.push(performance.now() - t0);
  const okTok = same(r.inputIds, f.input_ids) && same(r.positionIds, f.position_ids)
    && same(r.segmentIds, f.segment_ids) && same(r.optStart, f.opt_start) && same(r.optEnd, f.opt_end)
    && r.qStart === f.q[0] && r.qEnd === f.q[1];
  if (!okTok) {
    tokFail += 1;
    if (tokFail <= 3) console.log("token mismatch", f.item.id, r.inputIds.length, f.input_ids.length);
    continue;
  }
  const p = softmax(logits);
  const q = softmax(f.logits);
  const am = (v) => v.indexOf(Math.max(...v));
  if (am(p) !== am(q)) argFail += 1;
  maxDp = Math.max(maxDp, ...p.map((x, i) => Math.abs(x - q[i])));
}
ms.sort((a, b) => a - b);
const res = { model: arg("model"), n: fixtures.length, token_mismatch: tokFail, argmax_mismatch: argFail,
  max_abs_dp: maxDp, p50_ms: Math.round(ms[ms.length >> 1]), p95_ms: Math.round(ms[Math.floor(ms.length * 0.95)]),
  rss_mb: Math.round(process.memoryUsage().rss / 2 ** 20) };
res.pass = tokFail === 0 && argFail === 0 && maxDp < 1e-4;
console.log(JSON.stringify(res));
process.exit(res.pass ? 0 : 1);
