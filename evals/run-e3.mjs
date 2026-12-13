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

const e2Cfg = {
  top: 5, mode: "hybrid", docKinds: ["card", "post"], minCosine: 0.65,
  includeArchived: false, includeSuperseded: false, applyLivingTruth: true,
  dedupCanonical: true, mmrEnabled: true, mmrLambda: 1.0, mmrCosineCap: 0.92, maxPerDoc: 2,
  wideVecLimit: null, perCorpusQuota: 0, excludeBoilerplate: false, entityHardNegGate: false,
};

if (mode === "dev-sweep") {
  const devQ = loadJsonl(DEV_PATH);
  const rowsE2 = JSON.parse(readFileSync(`${STATE_DIR}/rows-e2-dev.json`, "utf8"));
  const candidates = [
    { name: "E3_v60_q0_b1_ent1", cfg: { ...e2Cfg, wideVecLimit: 60, perCorpusQuota: 0, excludeBoilerplate: true, entityHardNegGate: true, entityHardNegFloor: 0.90 } },
    { name: "E3_v60_q12_b1_ent1", cfg: { ...e2Cfg, wideVecLimit: 60, perCorpusQuota: 12, excludeBoilerplate: true, entityHardNegGate: true, entityHardNegFloor: 0.90 } },
    { name: "E3_v80_q12_b1_ent1", cfg: { ...e2Cfg, wideVecLimit: 80, perCorpusQuota: 12, excludeBoilerplate: true, entityHardNegGate: true, entityHardNegFloor: 0.90 } },
    { name: "E3_v100_q15_b1_ent1", cfg: { ...e2Cfg, wideVecLimit: 100, perCorpusQuota: 15, excludeBoilerplate: true, entityHardNegGate: true, entityHardNegFloor: 0.90 } },
  ];
  const out = [];
  for (const c of candidates) {
    console.error(`[E3] Testing ${c.name}...`);
    const rows = await runConfigOnSplit(store, devQ, vectors, c.cfg);
    const cmp = compareWithDup(rowsE2, rows);
    out.push({
      name: c.name,
      slice_gate: cmp.slice_gate.status,
      violations: cmp.slice_gate.violations,
      overall_pass: `${(cmp.metrics.overall_pass_rate.meanA*100).toFixed(1)}% -> ${(cmp.metrics.overall_pass_rate.meanB*100).toFixed(1)}% (p=${cmp.metrics.overall_pass_rate.pValue})`,
      recall5: `${(cmp.metrics.recall_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.recall_at_5.meanB*100).toFixed(1)}%`,
      mrr: `${(cmp.metrics.mrr.meanA*100).toFixed(1)}% -> ${(cmp.metrics.mrr.meanB*100).toFixed(1)}% (p=${cmp.metrics.mrr.pValue})`,
      ndcg5: `${(cmp.metrics.ndcg_at_5.meanA*100).toFixed(1)}% -> ${(cmp.metrics.ndcg_at_5.meanB*100).toFixed(1)}% (p=${cmp.metrics.ndcg_at_5.pValue})`,
      abst_all: `${(cmp.metrics.abstention.meanA*100).toFixed(1)}% -> ${(cmp.metrics.abstention.meanB*100).toFixed(1)}% (p=${cmp.metrics.abstention.pValue})`,
      abst_hard: `${(cmp.metrics.abstention_hard.meanA*100).toFixed(1)}% -> ${(cmp.metrics.abstention_hard.meanB*100).toFixed(1)}% (p=${cmp.metrics.abstention_hard.pValue})`,
      dup5: `${(cmp.metrics.dup_at_5.meanA*100).toFixed(2)}% -> ${(cmp.metrics.dup_at_5.meanB*100).toFixed(2)}%`,
      open_repos: `${(cmp.slice_tests.shad_open_repos.meanA*100).toFixed(1)}% -> ${(cmp.slice_tests.shad_open_repos.meanB*100).toFixed(1)}%`,
      sem: `${(cmp.slice_tests.semantic_paraphrase_crosslang.meanA*100).toFixed(1)}% -> ${(cmp.slice_tests.semantic_paraphrase_crosslang.meanB*100).toFixed(1)}%`,
      lat: cmp.latency_ms,
    });
  }
  console.log(JSON.stringify(out, null, 2));
} else if (mode === "eval-final") {
  const wArg = Number(process.argv[3] ?? 0); const wideVecLimit = wArg > 0 ? wArg : null;
  const perCorpusQuota = Number(process.argv[4] ?? 0);
  const e3Cfg = { ...e2Cfg, wideVecLimit, perCorpusQuota, excludeBoilerplate: true, entityHardNegGate: true, entityHardNegFloor: 0.90 };
  const devQ = loadJsonl(DEV_PATH);
  const hoQ = loadJsonl(HELDOUT_PATH);
  const devE2 = JSON.parse(readFileSync(`${STATE_DIR}/rows-e2-dev.json`, "utf8"));
  const hoE2 = JSON.parse(readFileSync(`${STATE_DIR}/rows-e2-heldout.json`, "utf8"));

  const devE3 = await runConfigOnSplit(store, devQ, vectors, e3Cfg);
  const hoE3 = await runConfigOnSplit(store, hoQ, vectors, e3Cfg);

  const post = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();
  const report = {
    generated_at: new Date().toISOString(),
    stage: "E3",
    telemetry_isolated: pre.s === post.s && pre.c === post.c,
    heldout_sha256: sha256File(HELDOUT_PATH),
    config: e3Cfg,
    dev: compareWithDup(devE2, devE3),
    heldout: compareWithDup(hoE2, hoE3),
    combined_180: compareWithDup([...devE2, ...hoE2], [...devE3, ...hoE3]),
    cost_usd: 0,
  };
  writeFileSync(`${STATE_DIR}/ablation-e3-latest.json`, JSON.stringify(report, null, 2));
  writeFileSync(`${STATE_DIR}/rows-e3-dev.json`, JSON.stringify(devE3));
  writeFileSync(`${STATE_DIR}/rows-e3-heldout.json`, JSON.stringify(hoE3));
  console.log(JSON.stringify({
    stage: "E3",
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
