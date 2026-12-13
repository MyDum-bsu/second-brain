#!/usr/bin/env node
import { writeFileSync } from "node:fs";
import { openVault } from "../src/vault/store.mjs";
import {
  DB_PATH, DEV_PATH, HELDOUT_PATH, STATE_DIR, sha256File,
  loadJsonl, loadCachedVectors, runConfigOnSplit, compareWithDup,
} from "./ablation-series.mjs";

const mode = process.argv[2] || "dev-sweep";
const vectors = loadCachedVectors();
const store = openVault(DB_PATH, { readOnly: true });
const pre = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();

const e1Cfg = { top: 5, mode: "hybrid", docKinds: ["card", "post"], minCosine: 0.65, includeArchived: false, includeSuperseded: false, applyLivingTruth: true, dedupCanonical: false, mmrEnabled: false };

if (mode === "dev-sweep") {
  const devQueries = loadJsonl(DEV_PATH);
  console.error("[E2] Running E1 baseline on Dev (108)...");
  const rowsE1 = await runConfigOnSplit(store, devQueries, vectors, e1Cfg);
  writeFileSync(`${STATE_DIR}/rows-e1-dev.json`, JSON.stringify(rowsE1));

  const candidates = [
    { name: "E2_lam65_cap90", cfg: { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda: 0.65, mmrCosineCap: 0.90, maxPerDoc: 2 } },
    { name: "E2_lam75_cap90", cfg: { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda: 0.75, mmrCosineCap: 0.90, maxPerDoc: 2 } },
    { name: "E2_lam85_cap90", cfg: { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda: 0.85, mmrCosineCap: 0.90, maxPerDoc: 2 } },
    { name: "E2_lam75_cap92", cfg: { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda: 0.75, mmrCosineCap: 0.92, maxPerDoc: 2 } },
    { name: "E2_lam85_cap92", cfg: { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda: 0.85, mmrCosineCap: 0.92, maxPerDoc: 2 } },
  ];

  const out = [];
  for (const c of candidates) {
    console.error(`[E2] Testing ${c.name}...`);
    const rows = await runConfigOnSplit(store, devQueries, vectors, c.cfg);
    const cmp = compareWithDup(rowsE1, rows);
    out.push({
      name: c.name,
      slice_gate: cmp.slice_gate.status,
      violations: cmp.slice_gate.violations,
      overall_pass: `${(cmp.metrics.overall_pass_rate.meanA*100).toFixed(1)}% -> ${(cmp.metrics.overall_pass_rate.meanB*100).toFixed(1)}% (p=${cmp.metrics.overall_pass_rate.pValue})`,
      recall5: `${(cmp.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.recall_at_5.meanB*100).toFixed(1)}%`,
      mrr: `${(cmp.metrics.mrr.meanA*100).toFixed(1)}% -> ${(cmp.metrics.mrr.meanB*100).toFixed(1)}% (p=${cmp.metrics.mrr.pValue})`,
      ndcg5: `${(cmp.metrics.ndcg_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.ndcg_at_5.meanB*100).toFixed(1)}% (p=${cmp.metrics.ndcg_at_5.pValue})`,
      dup5: `${(cmp.metrics.dup_at_5.meanA*100).toFixed(2)}% -> ${(cmp.metrics.dup_at_5.meanB*100).toFixed(2)}% (p=${cmp.metrics.dup_at_5.pValue})`,
      multi_hop: `${(cmp.metrics.multi_hop_recall.meanA*100).toFixed(1)}% -> ${(cmp.metrics.multi_hop_recall.meanB*100).toFixed(1)}%`,
      latency: cmp.latency_ms,
    });
  }
  console.log(JSON.stringify(out, null, 2));
} else if (mode === "eval-final") {
  const mmrLambda = Number(process.argv[3] || 0.75);
  const mmrCosineCap = Number(process.argv[4] || 0.90);
  const e2Cfg = { ...e1Cfg, dedupCanonical: true, mmrEnabled: true, mmrLambda, mmrCosineCap, maxPerDoc: 2 };
  const devQ = loadJsonl(DEV_PATH);
  const hoQ = loadJsonl(HELDOUT_PATH);

  const devE1 = await runConfigOnSplit(store, devQ, vectors, e1Cfg);
  const devE2 = await runConfigOnSplit(store, devQ, vectors, e2Cfg);
  const hoE1 = await runConfigOnSplit(store, hoQ, vectors, e1Cfg);
  const hoE2 = await runConfigOnSplit(store, hoQ, vectors, e2Cfg);

  const post = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();
  const report = {
    generated_at: new Date().toISOString(),
    stage: "E2",
    telemetry_isolated: pre.s === post.s && pre.c === post.c,
    heldout_sha256: sha256File(HELDOUT_PATH),
    config: e2Cfg,
    dev: compareWithDup(devE1, devE2),
    heldout: compareWithDup(hoE1, hoE2),
    combined_180: compareWithDup([...devE1, ...hoE1], [...devE2, ...hoE2]),
    cost_usd: 0,
  };
  writeFileSync(`${STATE_DIR}/ablation-e2-latest.json`, JSON.stringify(report, null, 2));
  writeFileSync(`${STATE_DIR}/rows-e2-dev.json`, JSON.stringify(devE2));
  writeFileSync(`${STATE_DIR}/rows-e2-heldout.json`, JSON.stringify(hoE2));
  console.log(JSON.stringify({
    stage: "E2",
    telemetry_isolated: report.telemetry_isolated,
    dev_gate: report.dev.slice_gate.status,
    ho_gate: report.heldout.slice_gate.status,
    dev_metrics: report.dev.metrics,
    ho_metrics: report.heldout.metrics,
    combined_metrics: report.combined_180.metrics,
    dev_lat: report.dev.latency_ms,
    ho_lat: report.heldout.latency_ms,
  }, null, 2));
}
store.close();
