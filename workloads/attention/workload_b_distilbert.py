#!/usr/bin/env python3
"""Workload B DistilBERT attention-layer Softmax measurement.

This script instruments one DistilBERT attention layer, exports identical
Q16.16 attention rows for the Prometheus coprocessor, and finalizes the
floating-point/software/coprocessor comparison required by Section V-C.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


Q16 = 1 << 16
MODEL_NAME = "textattack/distilbert-base-uncased-ag-news"
DATASET_NAME = "ag_news"
DATASET_SPLIT = "test"
TARGET_LAYER_INDEX = 3
TARGET_LAYER_PROSE = "layer 4 of 6"
DEFAULT_SEQUENCE_LENGTH = 64
DEFAULT_SAMPLES = 100
AG_NEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

EXP2_PTS_Q16 = [
    65536,
    68450,
    71495,
    74716,
    78085,
    81633,
    85355,
    89284,
    93423,
    97786,
    102391,
    107255,
    112401,
    117854,
    123642,
    129794,
    136350,
]
INV_LN2_Q16 = 94548
RECIP_M_Q30 = [
    -1010580540,
    -898293814,
    -803736570,
    -722936151,
    -653277082,
    -592834072,
    -540096489,
    -493846624,
    -453083640,
    -416972960,
    -384811362,
    -356001297,
    -330030611,
    -306457464,
    -284899613,
    -277094664,
]
RECIP_B_Q30 = [
    2084322364,
    1965017717,
    1858640818,
    1763238700,
    1677175463,
    1599074407,
    1527760126,
    1462211896,
    1401533158,
    1344924449,
    1291668851,
    1241119251,
    1192687225,
    1145832795,
    1100053996,
    1091060241,
]


def release_root() -> Path:
    return Path(__file__).resolve().parents[2]


def attention_root() -> Path:
    return Path(__file__).resolve().parent


def classifier_root() -> Path:
    return release_root() / "workloads" / "classifier"


sys.path.insert(0, str(classifier_root()))
from speech_commands_workload_a import (  # noqa: E402
    quantize_logits_q16,
    software_softmax_q16_taylor_shift_one,
)


@dataclass(frozen=True)
class Paths:
    root: Path
    cache: Path
    artifacts: Path
    results: Path
    plots: Path

    @classmethod
    def make(cls) -> "Paths":
        root = attention_root()
        return cls(
            root=root,
            cache=root / "cache",
            artifacts=root / "artifacts",
            results=root / "results",
            plots=root / "plots",
        )

    def mkdirs(self) -> None:
        for path in [self.cache, self.artifacts, self.results, self.plots]:
            path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_model_and_tokenizer(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    model.to(device)
    return model, tokenizer


def select_examples(tokenizer, samples: int, sequence_length: int) -> Tuple[List[int], List[str], List[int], Dict]:
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    selected_indices: List[int] = []
    texts: List[str] = []
    labels: List[int] = []
    scanned = 0

    for i, row in enumerate(dataset):
        scanned += 1
        token_ids = tokenizer(row["text"], add_special_tokens=True, truncation=False)["input_ids"]
        if len(token_ids) >= sequence_length:
            selected_indices.append(i)
            texts.append(row["text"])
            labels.append(int(row["label"]))
        if len(selected_indices) >= samples:
            break

    if len(selected_indices) < samples:
        raise RuntimeError(
            f"Only found {len(selected_indices)} {DATASET_SPLIT} examples with tokenized length "
            f">= {sequence_length}; requested {samples}."
        )

    stats = {
        "dataset": DATASET_NAME,
        "split": DATASET_SPLIT,
        "scanned_examples": scanned,
        "selected_examples": len(selected_indices),
        "selection_rule": f"first {samples} examples whose tokenized length is >= {sequence_length}",
    }
    return selected_indices, texts, labels, stats


def tokenize_texts(tokenizer, texts: List[str], sequence_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=sequence_length,
        return_tensors="pt",
    )
    mask_sums = enc["attention_mask"].sum(dim=1).cpu().numpy()
    if not np.all(mask_sums == sequence_length):
        raise RuntimeError("Selected examples unexpectedly contain padding after length filtering.")
    return {k: v.to(device) for k, v in enc.items()}


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == labels).float().mean().item())


def quantize_rows_q16(rows: np.ndarray) -> Tuple[np.ndarray, int]:
    q16, saturation = quantize_logits_q16(rows.reshape(-1, rows.shape[-1]))
    return q16.reshape(rows.shape), saturation


def softmax_fp_np(rows: np.ndarray) -> np.ndarray:
    x = rows.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def to_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def exp_approx_hls_q16(x_q16: int) -> int:
    x_min = -(8 << 16)
    if x_q16 < x_min:
        x_q16 = x_min

    t_q16 = (int(x_q16) * INV_LN2_Q16) >> 16
    k = t_q16 >> 16
    frac = t_q16 - (k << 16)
    idx = (frac >> 12) & 0xF
    rem = frac & 0x0FFF
    y0 = EXP2_PTS_Q16[idx]
    y1 = EXP2_PTS_Q16[idx + 1]
    y_frac = y0 + (((y1 - y0) * rem) >> 12)

    if k >= 0:
        return (y_frac << min(k, 15)) & 0xFFFFFFFF
    shift = -k
    if shift > 31:
        return 0
    return (y_frac >> shift) & 0xFFFFFFFF


def recip_sum_hls_q2_30(sum_q16: int) -> int:
    sum_q16 &= 0xFFFFFFFF
    if sum_q16 == 0:
        return 0x7FFFFFFF

    msb = sum_q16.bit_length() - 1
    if msb <= 15:
        x_q1_15_u = sum_q16 << (15 - msb)
    else:
        x_q1_15_u = sum_q16 >> (msb - 15)
    x_q1_15 = x_q1_15_u & 0xFFFF
    seg = (x_q1_15 - 0x8000) >> 11
    if seg > 15:
        seg = 15
    if seg < 0:
        seg = 0

    inv_x_q30 = ((RECIP_M_Q30[seg] * x_q1_15) >> 15) + RECIP_B_Q30[seg]
    e = msb - 16
    inv_sum = inv_x_q30 >> e if e >= 0 else inv_x_q30 << (-e)
    if inv_sum < 0:
        inv_sum = 0
    if inv_sum > 0x7FFFFFFF:
        inv_sum = 0x7FFFFFFF
    return inv_sum & 0xFFFFFFFF


def hardware_softmax_q16_hls(row_q16: np.ndarray) -> np.ndarray:
    vals = [to_i32(int(v)) for v in row_q16.tolist()]
    max_x = max(vals)
    exps = [exp_approx_hls_q16(v - max_x) for v in vals]
    sum64 = sum(exps)
    sum_q16 = 1 if sum64 == 0 else (sum64 & 0xFFFFFFFF)
    inv_sum = recip_sum_hls_q2_30(sum_q16)
    return np.asarray([((int(e) * inv_sum) >> 30) & 0xFFFFFFFF for e in exps], dtype=np.int64).astype(np.int32)


def compute_q16_softmax_matrix(q16_rows: np.ndarray, mode: str, progress: str | None = None) -> np.ndarray:
    flat = q16_rows.reshape(-1, q16_rows.shape[-1])
    out = np.empty_like(flat, dtype=np.int32)
    fn = software_softmax_q16_taylor_shift_one if mode == "software" else hardware_softmax_q16_hls
    t0 = time.time()
    for i, row in enumerate(flat):
        out[i] = fn(row)
        if progress and (i + 1) % 10000 == 0:
            print(f"{progress},{i + 1},{time.time() - t0:.1f}", flush=True)
    return out.reshape(q16_rows.shape)


@contextmanager
def patched_attention_softmax(model, layer_index: int, mode: str, capture: List[torch.Tensor] | None = None):
    attn = model.distilbert.transformer.layer[layer_index].attention
    original_forward = attn.forward

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.attention_head_size)
        query_layer = self.q_lin(hidden_states).view(*hidden_shape).transpose(1, 2)
        key_layer = self.k_lin(hidden_states).view(*hidden_shape).transpose(1, 2)
        value_layer = self.v_lin(hidden_states).view(*hidden_shape).transpose(1, 2)

        scores = torch.matmul(query_layer, key_layer.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        if capture is not None:
            capture.append(scores.detach().cpu())

        if mode == "fp":
            probs = torch.nn.functional.softmax(scores, dim=-1)
        else:
            scores_np = scores.detach().cpu().numpy().astype(np.float32)
            q16, _ = quantize_rows_q16(scores_np)
            path = "software" if mode == "software" else "hardware"
            probs_q16 = compute_q16_softmax_matrix(q16, path)
            probs_np = probs_q16.astype(np.float32) / float(Q16)
            probs = torch.from_numpy(probs_np).to(device=scores.device, dtype=scores.dtype)

        attn_output = torch.matmul(probs, value_layer)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.out_lin(attn_output)
        return attn_output, probs

    attn.forward = types.MethodType(forward, attn)
    try:
        yield
    finally:
        attn.forward = original_forward


@torch.no_grad()
def run_model(model, enc: Dict[str, torch.Tensor], labels: torch.Tensor, batch_size: int, mode: str) -> Tuple[float, np.ndarray]:
    logits_chunks: List[torch.Tensor] = []
    for start in range(0, labels.numel(), batch_size):
        stop = min(start + batch_size, labels.numel())
        batch = {k: v[start:stop] for k, v in enc.items()}
        with patched_attention_softmax(model, TARGET_LAYER_INDEX, mode):
            logits = model(**batch).logits
        logits_chunks.append(logits.detach().cpu())
    logits_all = torch.cat(logits_chunks, dim=0)
    acc = accuracy_from_logits(logits_all, labels.cpu())
    return acc, logits_all.numpy().astype(np.float32)


@torch.no_grad()
def capture_fp(model, enc: Dict[str, torch.Tensor], labels: torch.Tensor, batch_size: int) -> Tuple[float, np.ndarray, np.ndarray]:
    captures: List[torch.Tensor] = []
    logits_chunks: List[torch.Tensor] = []
    for start in range(0, labels.numel(), batch_size):
        stop = min(start + batch_size, labels.numel())
        batch = {k: v[start:stop] for k, v in enc.items()}
        with patched_attention_softmax(model, TARGET_LAYER_INDEX, "fp", captures):
            logits = model(**batch).logits
        logits_chunks.append(logits.detach().cpu())
    logits_all = torch.cat(logits_chunks, dim=0)
    scores = torch.cat(captures, dim=0).numpy().astype(np.float32)
    acc = accuracy_from_logits(logits_all, labels.cpu())
    return acc, logits_all.numpy().astype(np.float32), scores


def write_manifest(paths: Paths, selected_indices: List[int], texts: List[str], labels: List[int]) -> Path:
    path = paths.artifacts / "workload_b_selected_samples.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "dataset_index", "label_id", "label_name", "text"])
        for sample_index, (dataset_index, label_id, text) in enumerate(zip(selected_indices, labels, texts)):
            w.writerow([sample_index, dataset_index, label_id, AG_NEWS_LABELS[label_id], text])
    return path


def export_board_csv(paths: Paths, scores_q16: np.ndarray, labels: List[int]) -> Tuple[Path, Path, int]:
    if scores_q16.ndim != 4:
        raise ValueError(f"Expected scores_q16 shape (samples, heads, N, N), got {scores_q16.shape}")
    samples, heads, n, n2 = scores_q16.shape
    if n != n2:
        raise ValueError("Attention scores must be square.")

    input_path = paths.cache / "workload_b_coprocessor_inputs.csv"
    meta_path = paths.artifacts / "workload_b_row_metadata.csv"
    input_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0
    with input_path.open("w", newline="", encoding="utf-8") as fin, meta_path.open("w", newline="", encoding="utf-8") as fm:
        win = csv.writer(fin)
        wmeta = csv.writer(fm)
        win.writerow(["row_index", "label_id", *[f"logit_q16_{i}" for i in range(n)]])
        wmeta.writerow(["row_index", "sample_index", "label_id", "head_index", "query_index"])
        for sample_index in range(samples):
            for head_index in range(heads):
                for query_index in range(n):
                    row = scores_q16[sample_index, head_index, query_index]
                    win.writerow([row_count, labels[sample_index], *[int(v) for v in row.tolist()]])
                    wmeta.writerow([row_count, sample_index, labels[sample_index], head_index, query_index])
                    row_count += 1
    return input_path, meta_path, row_count


def prepare(args: argparse.Namespace) -> None:
    paths = Paths.make()
    paths.mkdirs()
    device = select_device(args.device)
    print(f"prepare_device,{device}", flush=True)
    model, tokenizer = load_model_and_tokenizer(device)
    selected_indices, texts, labels, selection_stats = select_examples(tokenizer, args.samples, args.sequence_length)
    enc = tokenize_texts(tokenizer, texts, args.sequence_length, device)
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)

    fp_acc, fp_logits, scores = capture_fp(model, enc, labels_tensor, args.batch_size)
    if scores.shape != (args.samples, model.config.n_heads, args.sequence_length, args.sequence_length):
        raise RuntimeError(f"Unexpected score tensor shape: {scores.shape}")

    q16_scores, q16_saturation = quantize_rows_q16(scores)
    fp_probs = softmax_fp_np(scores.reshape(-1, args.sequence_length)).reshape(scores.shape)
    print("prepare_software_softmax_begin", flush=True)
    software_probs_q16 = compute_q16_softmax_matrix(q16_scores, "software", "prepare_software_progress")
    print("prepare_hardware_emulation_begin", flush=True)
    hardware_probs_q16 = compute_q16_softmax_matrix(q16_scores, "hardware", "prepare_hardware_emul_progress")
    print("prepare_task_metrics_begin", flush=True)
    software_acc, software_logits = run_model(model, enc, labels_tensor, args.batch_size, "software")
    hardware_acc, hardware_logits = run_model(model, enc, labels_tensor, args.batch_size, "hardware")

    manifest_path = write_manifest(paths, selected_indices, texts, labels)
    input_csv, row_meta_csv, row_count = export_board_csv(paths, q16_scores, labels)

    np.save(paths.artifacts / "workload_b_scores_fp32.npy", scores)
    np.save(paths.artifacts / "workload_b_scores_q16.npy", q16_scores.astype(np.int32))
    np.save(paths.artifacts / "workload_b_fp_probs.npy", fp_probs.astype(np.float32))
    np.save(paths.artifacts / "workload_b_software_probs_q16.npy", software_probs_q16.astype(np.int32))
    np.save(paths.artifacts / "workload_b_hardware_emul_probs_q16.npy", hardware_probs_q16.astype(np.int32))
    np.save(paths.artifacts / "workload_b_labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(paths.artifacts / "workload_b_input_ids.npy", enc["input_ids"].detach().cpu().numpy().astype(np.int64))
    np.save(paths.artifacts / "workload_b_attention_mask.npy", enc["attention_mask"].detach().cpu().numpy().astype(np.int64))
    np.save(paths.artifacts / "workload_b_fp_logits.npy", fp_logits)
    np.save(paths.artifacts / "workload_b_software_logits.npy", software_logits)
    np.save(paths.artifacts / "workload_b_hardware_emul_logits.npy", hardware_logits)

    cfg = model.config
    summary = {
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "split": DATASET_SPLIT,
        "task": "AG News 4-class topic classification",
        "labels": AG_NEWS_LABELS,
        "selected_layer_prose": TARGET_LAYER_PROSE,
        "selected_layer_index": TARGET_LAYER_INDEX,
        "sequence_length_n": args.sequence_length,
        "samples": args.samples,
        "heads": int(cfg.n_heads),
        "attention_rows": int(row_count),
        "score_tensor_shape": list(scores.shape),
        "tokenization": {
            "padding": "max_length",
            "truncation": True,
            "max_length": args.sequence_length,
            "selection": "examples with tokenized length >= N; no padded rows after truncation",
            "attention_mask_handling": "all selected masks have sum N, so all query/key rows are valid",
        },
        "architecture": {
            "model_type": cfg.model_type,
            "layers": int(cfg.n_layers),
            "heads": int(cfg.n_heads),
            "hidden_dimension": int(cfg.dim),
            "feedforward_dimension": int(cfg.hidden_dim),
            "activation": cfg.activation,
            "normalization": "LayerNorm",
            "max_position_embeddings": int(cfg.max_position_embeddings),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
        },
        "selection_stats": selection_stats,
        "q16_score_saturation_count": int(q16_saturation),
        "task_accuracy": {
            "fp": fp_acc,
            "software_single_layer_replacement": software_acc,
            "coprocessor_equivalent_single_layer_replacement": hardware_acc,
        },
        "artifacts": {
            "selected_samples_csv": str(manifest_path),
            "row_metadata_csv": str(row_meta_csv),
            "board_input_csv": str(input_csv),
            "scores_fp32_npy": str(paths.artifacts / "workload_b_scores_fp32.npy"),
            "scores_q16_npy": str(paths.artifacts / "workload_b_scores_q16.npy"),
            "fp_probs_npy": str(paths.artifacts / "workload_b_fp_probs.npy"),
            "software_probs_q16_npy": str(paths.artifacts / "workload_b_software_probs_q16.npy"),
            "hardware_emul_probs_q16_npy": str(paths.artifacts / "workload_b_hardware_emul_probs_q16.npy"),
        },
    }
    write_json(paths.results / "workload_b_prepare_summary.json", summary)
    print(f"prepare_done,{paths.results / 'workload_b_prepare_summary.json'}", flush=True)


def run_board(args: argparse.Namespace) -> None:
    paths = Paths.make()
    input_csv = Path(args.input_csv).resolve() if args.input_csv else paths.cache / "workload_b_coprocessor_inputs.csv"
    output_csv = Path(args.output_csv).resolve() if args.output_csv else paths.results / "workload_b_coprocessor_probs.csv"
    cmd = [str(paths.root / "run_workload_b_coprocessor.sh")]
    if args.max_rows:
        cmd.extend(["--max-samples", str(args.max_rows)])
    if args.skip_fpga:
        cmd.append("--skip-fpga")
    if args.skip_ps_init:
        cmd.append("--skip-ps-init")
    env = os.environ.copy()
    env["WORKLOAD_B_N"] = str(args.sequence_length)
    env["WORKLOAD_B_INPUT_CSV"] = str(input_csv)
    env["WORKLOAD_B_OUTPUT_CSV"] = str(output_csv)
    print(f"run_board_cmd,{' '.join(cmd)}", flush=True)
    print(f"run_board_input,{input_csv}", flush=True)
    print(f"run_board_output,{output_csv}", flush=True)
    subprocess.run(cmd, cwd=release_root(), env=env, check=True)


def load_coprocessor_probs(path: Path, expected_rows: int, n: int) -> Tuple[np.ndarray, Dict]:
    probs = np.empty((expected_rows, n), dtype=np.int32)
    cycles: List[int] = []
    sums: List[int] = []
    row_seen = 0
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["row_index"])
            if idx >= expected_rows:
                raise RuntimeError(f"Unexpected row index {idx}, expected < {expected_rows}")
            probs[idx] = [int(row[f"prob_q16_{i}"]) for i in range(n)]
            cycles.append(int(float(row["cycles"])))
            sums.append(int(float(row["coprocessor_sum_q16"])))
            row_seen += 1
    if row_seen != expected_rows:
        raise RuntimeError(f"Coprocessor output has {row_seen} rows; expected {expected_rows}")
    stats = {
        "rows": row_seen,
        "cycles_mean": float(np.mean(cycles)) if cycles else None,
        "cycles_min": int(np.min(cycles)) if cycles else None,
        "cycles_max": int(np.max(cycles)) if cycles else None,
        "sum_q16_mean": float(np.mean(sums)) if sums else None,
        "sum_q16_min": int(np.min(sums)) if sums else None,
        "sum_q16_max": int(np.max(sums)) if sums else None,
        "sum_prob_mean": float(np.mean(np.asarray(sums, dtype=np.float64) / Q16)) if sums else None,
        "sum_prob_min": float(np.min(np.asarray(sums, dtype=np.float64) / Q16)) if sums else None,
        "sum_prob_max": float(np.max(np.asarray(sums, dtype=np.float64) / Q16)) if sums else None,
    }
    return probs, stats


def l1_stats(path_name: str, probs: np.ndarray, fp_probs: np.ndarray) -> Dict:
    l1 = np.abs(probs.astype(np.float64) / Q16 - fp_probs.reshape(probs.shape)).sum(axis=1)
    return {
        f"{path_name}_mean_l1": float(np.mean(l1)),
        f"{path_name}_median_l1": float(np.median(l1)),
        f"{path_name}_p95_l1": float(np.percentile(l1, 95)),
        f"{path_name}_max_l1": float(np.max(l1)),
    }


def write_divergence_csv(path: Path, stats: Dict) -> None:
    fields = [
        "path",
        "mean_l1",
        "median_l1",
        "p95_l1",
        "max_l1",
    ]
    rows = [
        [
            "software",
            stats["software_mean_l1"],
            stats["software_median_l1"],
            stats["software_p95_l1"],
            stats["software_max_l1"],
        ],
        [
            "coprocessor",
            stats["coprocessor_mean_l1"],
            stats["coprocessor_median_l1"],
            stats["coprocessor_p95_l1"],
            stats["coprocessor_max_l1"],
        ],
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def plot_figure5(path: Path, summary: Dict) -> None:
    l1_names = ["FP", "Coprocessor", "Software"]
    l1_values = [
        0.0,
        summary["divergence"]["coprocessor_mean_l1"],
        summary["divergence"]["software_mean_l1"],
    ]
    acc_names = ["FP", "Coprocessor", "Software"]
    acc_values = [
        summary["task_accuracy"]["fp"],
        summary["task_accuracy"]["coprocessor_equivalent_single_layer_replacement"],
        summary["task_accuracy"]["software_single_layer_replacement"],
    ]
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), dpi=180)
    axes[0].bar(l1_names, l1_values, color=colors)
    axes[0].set_ylabel("Mean L1 divergence")
    axes[0].set_ylim(0, max(l1_values) * 1.18 if max(l1_values) > 0 else 1)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(acc_names, acc_values, color=colors)
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(max(0.0, min(acc_values) - 0.08), min(1.0, max(acc_values) + 0.04))
    axes[1].grid(axis="y", alpha=0.25)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_figure5_pgf(path: Path, summary: Dict) -> None:
    l1_cop = summary["divergence"]["coprocessor_mean_l1"]
    l1_sw = summary["divergence"]["software_mean_l1"]
    acc_fp = summary["task_accuracy"]["fp"]
    acc_cop = summary["task_accuracy"]["coprocessor_equivalent_single_layer_replacement"]
    acc_sw = summary["task_accuracy"]["software_single_layer_replacement"]
    path.write_text(
        "\n".join(
            [
                "% Auto-generated by workloads/attention/workload_b_distilbert.py finalize",
                f"\\newcommand{{\\WorkloadBLoneCoprocessor}}{{{l1_cop:.6f}}}",
                f"\\newcommand{{\\WorkloadBLoneSoftware}}{{{l1_sw:.6f}}}",
                f"\\newcommand{{\\WorkloadBAccFP}}{{{acc_fp:.4f}}}",
                f"\\newcommand{{\\WorkloadBAccCoprocessor}}{{{acc_cop:.4f}}}",
                f"\\newcommand{{\\WorkloadBAccSoftware}}{{{acc_sw:.4f}}}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_audit(paths: Paths, summary: Dict) -> Path:
    audit = paths.results / "workload_b_audit.md"
    div = summary["divergence"]
    acc = summary["task_accuracy"]
    lines = [
        "# Workload B Audit",
        "",
        f"- Model: `{summary['model']}`",
        f"- Dataset/task: {summary['dataset']} {summary['split']}, {summary['task']}",
        f"- Architecture: {summary['architecture']['layers']} layers, {summary['architecture']['heads']} heads, hidden {summary['architecture']['hidden_dimension']}, FFN {summary['architecture']['feedforward_dimension']}, {summary['architecture']['normalization']}, {summary['architecture']['activation']}, {summary['architecture']['parameter_count']:,} parameters.",
        f"- Target layer: {summary['selected_layer_prose']} (code index {summary['selected_layer_index']}).",
        f"- Fixed measured sequence length: N={summary['sequence_length_n']}; DistilBERT supports up to {summary['architecture']['max_position_embeddings']}, but this experiment fixes every attention row at N={summary['sequence_length_n']}.",
        f"- Samples: {summary['samples']}; valid attention rows: {summary['attention_rows']} ({summary['samples']} samples x {summary['heads']} heads x {summary['sequence_length_n']} query rows).",
        "- Tokenization: selected examples have tokenized length >= N, then are truncated/padded to max_length=N; all attention masks sum to N, so no padded rows are included.",
        "- Identical logits: the same captured FP32 pre-Softmax rows are quantized to Q16.16 and used for both RV32I/M software and Prometheus coprocessor paths.",
        f"- Q16.16 score saturation count: {summary['q16_score_saturation_count']}.",
        "",
        "## Divergence",
        "",
        f"- Coprocessor mean L1: {div['coprocessor_mean_l1']:.6f}; median {div['coprocessor_median_l1']:.6f}; p95 {div['coprocessor_p95_l1']:.6f}; max {div['coprocessor_max_l1']:.6f}.",
        f"- Software mean L1: {div['software_mean_l1']:.6f}; median {div['software_median_l1']:.6f}; p95 {div['software_p95_l1']:.6f}; max {div['software_max_l1']:.6f}.",
        "",
        "## Task Metric",
        "",
        f"- FP accuracy: {acc['fp']:.4f}",
        f"- Coprocessor-equivalent single-layer replacement accuracy: {acc['coprocessor_equivalent_single_layer_replacement']:.4f}",
        f"- RV32I/M software single-layer replacement accuracy: {acc['software_single_layer_replacement']:.4f}",
        "",
        "## Board/Emulation Check",
        "",
        f"- Coprocessor output rows: {summary['coprocessor_output']['rows']}.",
        f"- HLS-equivalent emulation vs board max absolute Q16.16 difference: {summary['coprocessor_vs_emulation']['max_abs_q16_diff']}.",
        f"- HLS-equivalent emulation vs board mean absolute Q16.16 difference: {summary['coprocessor_vs_emulation']['mean_abs_q16_diff']:.6f}.",
        "- This legacy DistilBERT path uses matched PWL+reciprocal arithmetic for task-metric substitution and measured board coprocessor outputs for row-level divergence.",
    ]
    audit.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


def finalize(args: argparse.Namespace) -> None:
    paths = Paths.make()
    prepare_summary_path = paths.results / "workload_b_prepare_summary.json"
    if not prepare_summary_path.exists():
        raise RuntimeError(f"Missing {prepare_summary_path}; run prepare first.")
    summary = read_json(prepare_summary_path)
    n = int(summary["sequence_length_n"])
    expected_rows = int(summary["attention_rows"])
    output_csv = Path(args.output_csv).resolve() if args.output_csv else paths.results / "workload_b_coprocessor_probs.csv"

    fp_probs = np.load(paths.artifacts / "workload_b_fp_probs.npy").reshape(expected_rows, n)
    software_probs = np.load(paths.artifacts / "workload_b_software_probs_q16.npy").reshape(expected_rows, n)
    emul_probs = np.load(paths.artifacts / "workload_b_hardware_emul_probs_q16.npy").reshape(expected_rows, n)
    coprocessor_probs, cop_stats = load_coprocessor_probs(output_csv, expected_rows, n)

    divergence = {}
    divergence.update(l1_stats("software", software_probs, fp_probs))
    divergence.update(l1_stats("coprocessor", coprocessor_probs, fp_probs))
    emul_diff = np.abs(coprocessor_probs.astype(np.int64) - emul_probs.astype(np.int64))
    summary["divergence"] = divergence
    summary["coprocessor_output"] = cop_stats
    summary["coprocessor_vs_emulation"] = {
        "max_abs_q16_diff": int(emul_diff.max()),
        "mean_abs_q16_diff": float(emul_diff.mean()),
        "nonzero_q16_diff_count": int(np.count_nonzero(emul_diff)),
    }
    summary["artifacts"]["board_output_csv"] = str(output_csv)
    summary["artifacts"]["divergence_csv"] = str(paths.results / "workload_b_divergence.csv")
    summary["artifacts"]["figure5_png"] = str(paths.plots / "workload_b_figure5.png")
    summary["artifacts"]["figure5_pgf_macros"] = str(paths.results / "workload_b_figure5_values.tex")

    write_divergence_csv(paths.results / "workload_b_divergence.csv", divergence)
    plot_figure5(paths.plots / "workload_b_figure5.png", summary)
    write_figure5_pgf(paths.results / "workload_b_figure5_values.tex", summary)
    audit_path = write_audit(paths, summary)
    summary["artifacts"]["audit_md"] = str(audit_path)
    write_json(paths.results / "workload_b_summary.json", summary)
    print(f"finalize_done,{paths.results / 'workload_b_summary.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Capture scores, compute local paths, and export board CSV.")
    p_prepare.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    p_prepare.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    p_prepare.add_argument("--batch-size", type=int, default=8)
    p_prepare.add_argument("--device", default="auto")
    p_prepare.set_defaults(func=prepare)

    p_board = sub.add_parser("run-board", help="Run exported attention rows through PYNQ-Z1 coprocessor.")
    p_board.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    p_board.add_argument("--input-csv")
    p_board.add_argument("--output-csv")
    p_board.add_argument("--max-rows", type=int, default=0)
    p_board.add_argument("--skip-fpga", action="store_true")
    p_board.add_argument("--skip-ps-init", action="store_true")
    p_board.set_defaults(func=run_board)

    p_finalize = sub.add_parser("finalize", help="Merge board results, compute metrics, and generate figure/audit.")
    p_finalize.add_argument("--output-csv")
    p_finalize.set_defaults(func=finalize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
