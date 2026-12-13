#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import { openVault } from "../src/vault/store.mjs";
import {
  DB_PATH, DEV_PATH, HELDOUT_PATH, STATE_DIR, sha256File,
  loadJsonl, loadCachedVectors, runConfigOnSplit, compareWithDup,
} from "./ablation-series.mjs";

const mode = process.argv[2] || "dev-sweep";
const vectors = loadCachedVectors();
const store = openVault(DB_PATH, { readOnly: true });
const pre = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();

const e3BaseCfg = {
  top: 5, mode: "hybrid", docKinds: ["card", "post"], minCosine: 0.65,
  includeArchived: false, includeSuperseded: false, applyLivingTruth: true,
  dedupCanonical: true, mmrEnabled: true, mmrLambda: 1.0, mmrCosineCap: 0.92, maxPerDoc: 2,
  wideVecLimit: null, perCorpusQuota: 0, excludeBoilerplate: true,
  entityHardNegGate: true, entityHardNegFloor: 0.90,
  stemMorphology: false,
};

if (mode === "dev-sweep") {
  const devQ = loadJsonl(DEV_PATH);
  const rowsE3PreHdr = JSON.parse(readFileSync(`${STATE_DIR}/rows-e3-dev.json`, "utf8"));

  // 1. FTS5-only ablation: stemMorphology=false vs stemMorphology=true (on Dev 108)
  console.error("[E4] Running FTS-only (stem=false) on Dev...");
  const ftsOff = await runConfigOnSplit(store, devQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: false });
  console.error("[E4] Running FTS-only (stem=true) on Dev...");
  const ftsOn = await runConfigOnSplit(store, devQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: true });
  const cmpFts = compareWithDup(ftsOff, ftsOn);

  // 2. Hybrid ablations vs E3 (pre-header baseline):
  //    a) E4_headers_only (structural headers in vault_fts.title_text, stem=false)
  //    b) E4_headers_plus_stem (structural headers + RU/EN stemming)
  const arms = [
    { name: "E4_headers_only", cfg: { ...e3BaseCfg, stemMorphology: false } },
    { name: "E4_headers_plus_stem", cfg: { ...e3BaseCfg, stemMorphology: true } },
  ];
  const hybridOut = [];
  for (const a of arms) {
    console.error(`[E4] Running Hybrid ${a.name} on Dev...`);
    const rows = await runConfigOnSplit(store, devQ, vectors, a.cfg);
    const cmp = compareWithDup(rowsE3PreHdr, rows);
    hybridOut.push({
      name: a.name,
      slice_gate: cmp.slice_gate.status,
      violations: cmp.slice_gate.violations,
      overall_pass: `${(cmp.metrics.overall_pass_rate.meanA*100).toFixed(1)}% -> ${(cmp.metrics.overall_pass_rate.meanB*100).toFixed(1)}% (p=${cmp.metrics.overall_pass_rate.pValue})`,
      recall5: `${(cmp.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.recall_at_5.meanB*100).toFixed(1)}% (p=${cmp.metrics.recall_at_5.pValue})`,
      mrr: `${(cmp.metrics.mrr.meanA*100).toFixed(1)}% -> ${(cmp.metrics.mrr.meanB*100).toFixed(1)}% (p=${cmp.metrics.mrr.pValue})`,
      ndcg5: `${(cmp.metrics.ndcg_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.ndcg_at_5.meanB*100).toFixed(1)}% (p=${cmp.metrics.ndcg_at_5.pValue})`,
      abst_all: `${(cmp.metrics.abstention.meanA*100).toFixed(1)}% -> ${(cmp.metrics.abstention.meanB*100).toFixed(1)}%`,
      dup5: `${(cmp.metrics.dup_at_5.meanA*100).toFixed(2)}% -> ${(cmp.metrics.dup_at_5.meanB*100).toFixed(2)}%`,
      slice_deltas: Object.fromEntries(Object.entries(cmp.slice_tests).map(([k, v]) => [k, `${(v.meanA*100).toFixed(1)}%->${(v.meanB*100).toFixed(1)}%`])),
      lat: cmp.latency_ms,
    });
  }

  console.log(JSON.stringify({
    fts_only_stem_delta: {
      overall_pass: `${(cmpFts.metrics.overall_pass_rate.meanA*100).toFixed(1)}% -> ${(cmpFts.metrics.overall_pass_rate.meanB*100).toFixed(1)}% (p=${cmpFts.metrics.overall_pass_rate.pValue})`,
      recall5: `${(cmpFts.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(cmpFts.metrics.recall_at_5.meanB*100).toFixed(1)}% (p=${cmpFts.metrics.recall_at_5.pValue})`,
      mrr: `${(cmpFts.metrics.mrr.meanA*100).toFixed(1)}% -> ${(cmpFts.metrics.mrr.meanB*100).toFixed(1)}% (p=${cmpFts.metrics.mrr.pValue})`,
      ndcg5: `${(cmpFts.metrics.ndcg_at_5.meanA*100).toFixed(1)}% -> ${(cmpFts.metrics.ndcg_at_5.meanB*100).toFixed(1)}% (p=${cmpFts.metrics.ndcg_at_5.pValue})`,
      slice_gate: cmpFts.slice_gate.status,
      lat: cmpFts.latency_ms,
    },
    hybrid_arms: hybridOut,
  }, null, 2));
} else if (mode === "eval-final") {
  const stemMorphology = process.argv[3] === "true";
  const e4Cfg = { ...e3BaseCfg, stemMorphology };
  const devQ = loadJsonl(DEV_PATH);
  const hoQ = loadJsonl(HELDOUT_PATH);
  const devE3 = JSON.parse(readFileSync(`${STATE_DIR}/rows-e3-dev.json`, "utf8"));
  const hoE3 = JSON.parse(readFileSync(`${STATE_DIR}/rows-e3-heldout.json`, "utf8"));

  // Also record FTS-only Dev & Held-Out lift for E4 transparency
  const ftsOffDev = await runConfigOnSplit(store, devQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: false });
  const ftsOnDev = await runConfigOnSplit(store, devQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: true });
  const ftsOffHo = await runConfigOnSplit(store, hoQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: false });
  const ftsOnHo = await runConfigOnSplit(store, hoQ, vectors, { ...e3BaseCfg, mode: "fts", stemMorphology: true });

  const devE4 = await runConfigOnSplit(store, devQ, vectors, e4Cfg);
  const hoE4 = await runConfigOnSplit(store, hoQ, vectors, e4Cfg);

  const post = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();
  const report = {
    generated_at: new Date().toISOString(),
    stage: "E4",
    telemetry_isolated: pre.s === post.s && pre.c === post.c,
    heldout_sha256: sha256File(HELDOUT_PATH),
    config: e4Cfg,
    fts_only_dev: compareWithDup(ftsOffDev, ftsOnDev),
    fts_only_heldout: compareWithDup(ftsOffHo, ftsOnHo),
    dev: compareWithDup(devE3, devE4),
    heldout: compareWithDup(hoE3, hoE4),
    combined_180: compareWithDup([...devE3, ...hoE3], [...devE4, ...hoE4]),
    cost_usd: 0,
  };
  writeFileSync(`${STATE_DIR}/ablation-e4-latest.json`, JSON.stringify(report, null, 2));
  writeFileSync(`${STATE_DIR}/rows-e4-dev.json`, JSON.stringify(devE4));
  writeFileSync(`${STATE_DIR}/rows-e4-heldout.json`, JSON.stringify(hoE4));
  console.log(JSON.stringify({
    stage: "E4",
    telemetry_isolated: report.telemetry_isolated,
    stemMorphology,
    fts_only_dev_recall5: `${(report.fts_only_dev.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(report.fts_only_dev.metrics.recall_at_5.meanB*100).toFixed(1)}% (p=${report.fts_only_dev.metrics.recall_at_5.pValue})`,
    fts_only_ho_recall5: `${(report.fts_only_heldout.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(report.fts_only_heldout.metrics.recall_at_5.meanB*100).toFixed(1)}% (p=${report.fts_only_heldout.metrics.recall_at_5.pValue})`,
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
