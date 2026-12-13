#!/usr/bin/env python3
"""Persistent JSONL CPU ONNX INT8 reranker worker for BAAI/bge-reranker-v2-m3."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_MODEL_DIR = str(Path.home() / ".local/share/second-brain/reranker")
ONNX_CANDIDATES = (
    "onnx/model_int8.onnx",
    "model_int8.onnx",
    "onnx/model_quantized.onnx",
    "model_quantized.onnx",
    "onnx/model.onnx",
    "model.onnx",
)


def resolve_model_path(model_dir: Path) -> Path:
    for rel in ONNX_CANDIDATES:
        candidate = model_dir / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No ONNX model found under {model_dir}")


def load_pad_token_id(model_dir: Path, tokenizer: Tokenizer) -> int:
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("pad_token_id"), int):
                return cfg["pad_token_id"]
        except (OSError, ValueError):
            pass
    pad_id = tokenizer.token_to_id("<pad>")
    return int(pad_id) if pad_id is not None else 1


def sigmoid(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


def score_batch(
    session: ort.InferenceSession,
    input_names: set[str],
    tokenizer: Tokenizer,
    query: str,
    passages: list[str],
    max_length: int,
) -> list[float]:
    if not passages:
        return []
    clamped_len = max(16, min(8192, int(max_length)))
    tokenizer.enable_truncation(max_length=clamped_len)
    pairs = [(str(query), str(p)) for p in passages]
    encodings = tokenizer.encode_batch(pairs)
    input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
    attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
    feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = np.asarray([e.type_ids for e in encodings], dtype=np.int64)
    outputs = session.run(None, feeds)
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.ndim == 2 and logits.shape[1] == 1:
        flat = logits[:, 0]
    elif logits.ndim == 2 and logits.shape[1] >= 2:
        flat = logits[:, -1]
    else:
        flat = logits.reshape(-1)
    probs = sigmoid(flat)
    return [round(float(x), 6) for x in probs]


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    t0 = time.perf_counter()
    model_dir = Path(os.environ.get("PI_RERANK_MODEL_DIR") or DEFAULT_MODEL_DIR)
    try:
        threads = max(1, int(os.environ.get("PI_RERANK_THREADS") or "4"))
    except ValueError:
        threads = 4

    model_path = resolve_model_path(model_dir)
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json under {model_dir}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id = load_pad_token_id(model_dir, tokenizer)
    tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}

    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    emit({"ready": True, "load_ms": load_ms, "threads": threads})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            query = req.get("query", "")
            passages = req.get("passages", [])
            if not isinstance(passages, list):
                raise ValueError("passages must be a list")
            max_length = int(req.get("max_length", 224))
            req_t0 = time.perf_counter()
            scores = score_batch(session, input_names, tokenizer, query, passages, max_length)
            elapsed_ms = round((time.perf_counter() - req_t0) * 1000.0, 2)
            emit({"id": req_id, "scores": scores, "elapsed_ms": elapsed_ms})
        except Exception as exc:  # noqa: BLE001
            emit({"id": req_id, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
