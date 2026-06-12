#!/usr/bin/env python3
"""Workload B DistilGPT2/WikiText-2 attention experiments.

The script reuses fixed-point Softmax helpers from the earlier Workload B
module and writes generated tensors under workloads/attention/extensions/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

RELEASE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RELEASE_ROOT))
from workloads.attention import workload_b_distilbert as base


DEFAULT_TRACK1_RUN_ID = "track1_imdb_distilbert_n128_s1000"
DEFAULT_TRACK2_RUN_ID = "track2_distilgpt2_wikitext_n128_s1000"


@dataclass(frozen=True)
class RunPaths:
    root: Path
    cache: Path
    artifacts: Path
    results: Path
    plots: Path

    @classmethod
    def make(cls, run_id: str) -> "RunPaths":
        root = Path(__file__).resolve().parent / "extensions" / run_id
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


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def classification_metrics(logits: np.ndarray, labels: np.ndarray, reference_logits: np.ndarray | None = None) -> Dict:
    probs = softmax_np(logits)
    log_probs = np.log(np.maximum(probs, 1.0e-300))
    ce = -log_probs[np.arange(labels.size), labels]
    pred = logits.argmax(axis=1)
    metrics = {
        "accuracy": float(np.mean(pred == labels)),
        "cross_entropy_mean": float(np.mean(ce)),
        "cross_entropy_median": float(np.median(ce)),
        "cross_entropy_p95": float(np.percentile(ce, 95)),
        "cross_entropy_max": float(np.max(ce)),
    }
    if reference_logits is not None:
        ref_probs = softmax_np(reference_logits)
        ref_log_probs = np.log(np.maximum(ref_probs, 1.0e-300))
        kl = np.sum(ref_probs * (ref_log_probs - log_probs), axis=1)
        logit_delta = logits.astype(np.float64) - reference_logits.astype(np.float64)
        metrics.update(
            {
                "output_kl_mean_vs_fp": float(np.mean(kl)),
                "output_kl_p95_vs_fp": float(np.percentile(kl, 95)),
                "logit_l2_mean_vs_fp": float(np.mean(np.linalg.norm(logit_delta, axis=1))),
                "logit_linf_max_vs_fp": float(np.max(np.abs(logit_delta))),
            }
        )
    return metrics


def write_selected_samples(path: Path, indices: List[int], texts: List[str], labels: List[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "dataset_index", "label_id", "text"])
        for sample_index, (dataset_index, label_id, text) in enumerate(zip(indices, labels, texts)):
            w.writerow([sample_index, dataset_index, label_id, text])


def select_text_examples(
    tokenizer,
    dataset_name: str,
    split: str,
    text_field: str,
    label_field: str,
    samples: int,
    sequence_length: int,
) -> Tuple[List[int], List[str], List[int], Dict]:
    dataset = load_dataset(dataset_name, split=split)
    selected_indices: List[int] = []
    texts: List[str] = []
    labels: List[int] = []
    scanned = 0
    for i, row in enumerate(dataset):
        scanned += 1
        text = row[text_field]
        token_ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        if len(token_ids) >= sequence_length:
            selected_indices.append(i)
            texts.append(text)
            labels.append(int(row[label_field]))
        if len(selected_indices) >= samples:
            break
    if len(selected_indices) < samples:
        raise RuntimeError(
            f"Only found {len(selected_indices)} examples with tokenized length >= {sequence_length}; "
            f"requested {samples}."
        )
    stats = {
        "dataset": dataset_name,
        "split": split,
        "text_field": text_field,
        "label_field": label_field,
        "scanned_examples": scanned,
        "selected_examples": len(selected_indices),
        "selection_rule": f"first {samples} examples whose tokenized length is >= {sequence_length}",
    }
    return selected_indices, texts, labels, stats


def l1_summary(name: str, probs_q16: np.ndarray, fp_probs: np.ndarray) -> Dict:
    rows = probs_q16.reshape(-1, probs_q16.shape[-1]).astype(np.float64) / base.Q16
    ref = fp_probs.reshape(rows.shape)
    l1 = np.abs(rows - ref).sum(axis=1)
    sums = rows.sum(axis=1)
    return {
        f"{name}_mean_l1": float(np.mean(l1)),
        f"{name}_median_l1": float(np.median(l1)),
        f"{name}_p95_l1": float(np.percentile(l1, 95)),
        f"{name}_max_l1": float(np.max(l1)),
        f"{name}_sum_mean": float(np.mean(sums)),
        f"{name}_sum_min": float(np.min(sums)),
        f"{name}_sum_max": float(np.max(sums)),
    }


def run_track1_prepare(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    paths.mkdirs()
    device = base.select_device(args.device)
    print(f"track1_prepare_device,{device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()
    model.to(device)

    indices, texts, labels, selection_stats = select_text_examples(
        tokenizer,
        args.dataset,
        args.split,
        args.text_field,
        args.label_field,
        args.samples,
        args.sequence_length,
    )
    enc = base.tokenize_texts(tokenizer, texts, args.sequence_length, device)
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    labels_np = np.asarray(labels, dtype=np.int64)

    base.TARGET_LAYER_INDEX = args.layer_index
    t0 = time.time()
    fp_acc, fp_logits, scores = base.capture_fp(model, enc, labels_tensor, args.batch_size)
    print(f"track1_capture_done,{scores.shape},{time.time() - t0:.1f}", flush=True)
    expected_shape = (args.samples, model.config.n_heads, args.sequence_length, args.sequence_length)
    if scores.shape != expected_shape:
        raise RuntimeError(f"Unexpected score tensor shape {scores.shape}, expected {expected_shape}")

    q16_scores, saturation = base.quantize_rows_q16(scores)
    fp_probs = base.softmax_fp_np(scores.reshape(-1, args.sequence_length)).reshape(scores.shape).astype(np.float32)

    print("track1_software_softmax_begin", flush=True)
    software_probs_q16 = base.compute_q16_softmax_matrix(q16_scores, "software", "track1_software_progress")
    print("track1_hardware_emulation_begin", flush=True)
    hardware_probs_q16 = base.compute_q16_softmax_matrix(q16_scores, "hardware", "track1_hardware_progress")

    print("track1_task_metrics_begin", flush=True)
    software_acc, software_logits = base.run_model(model, enc, labels_tensor, args.batch_size, "software")
    hardware_acc, hardware_logits = base.run_model(model, enc, labels_tensor, args.batch_size, "hardware")

    write_selected_samples(paths.artifacts / "selected_samples.csv", indices, texts, labels)
    np.save(paths.artifacts / "attention_scores_fp32.npy", scores)
    np.save(paths.artifacts / "attention_scores_q16.npy", q16_scores.astype(np.int32))
    np.save(paths.artifacts / "attention_mask.npy", enc["attention_mask"].detach().cpu().numpy().astype(np.int64))
    np.save(paths.artifacts / "input_ids.npy", enc["input_ids"].detach().cpu().numpy().astype(np.int64))
    np.save(paths.artifacts / "labels.npy", labels_np)
    np.save(paths.artifacts / "fp_logits.npy", fp_logits)
    np.save(paths.artifacts / "software_logits.npy", software_logits)
    np.save(paths.artifacts / "hardware_emul_logits.npy", hardware_logits)

    # Save the full probability tensors only when requested. They are large for
    # N=128, S=1000; summary metrics are enough for audit and plotting.
    if args.save_prob_tensors:
        np.save(paths.artifacts / "fp_probs.npy", fp_probs.astype(np.float32))
        np.save(paths.artifacts / "software_probs_q16.npy", software_probs_q16.astype(np.int32))
        np.save(paths.artifacts / "hardware_emul_probs_q16.npy", hardware_probs_q16.astype(np.int32))

    board_scores_q16 = q16_scores[: args.board_samples]
    board_labels = labels[: args.board_samples]
    board_input_csv, board_meta_csv, board_rows = base.export_board_csv(paths, board_scores_q16, board_labels)

    divergence = {}
    divergence.update(l1_summary("software", software_probs_q16, fp_probs))
    divergence.update(l1_summary("coprocessor_equivalent", hardware_probs_q16, fp_probs))

    task_metrics = {
        "fp": classification_metrics(fp_logits, labels_np),
        "software": classification_metrics(software_logits, labels_np, fp_logits),
        "coprocessor_equivalent": classification_metrics(hardware_logits, labels_np, fp_logits),
    }
    task_metrics["fp"]["accuracy"] = fp_acc
    task_metrics["software"]["accuracy"] = software_acc
    task_metrics["coprocessor_equivalent"]["accuracy"] = hardware_acc

    cfg = model.config
    summary = {
        "run_id": args.run_id,
        "track": "track1_distilbert_classifier_n128",
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "task": "IMDB binary sentiment classification",
        "selected_layer_index": args.layer_index,
        "selected_layer_prose": "layer 4 of 6",
        "sequence_length_n": args.sequence_length,
        "samples": args.samples,
        "board_samples": args.board_samples,
        "heads": int(cfg.n_heads),
        "attention_rows_full": int(args.samples * cfg.n_heads * args.sequence_length),
        "attention_rows_board_subset": int(board_rows),
        "score_tensor_shape": list(scores.shape),
        "tokenization": {
            "padding": "max_length",
            "truncation": True,
            "max_length": args.sequence_length,
            "selection": "examples with tokenized length >= N; no padded rows after truncation",
            "attention_mask_handling": "all selected masks have sum N",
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
        "q16_score_saturation_count": int(saturation),
        "divergence_full_local": divergence,
        "task_metrics": task_metrics,
        "artifacts": {
            "selected_samples_csv": str(paths.artifacts / "selected_samples.csv"),
            "attention_scores_fp32_npy": str(paths.artifacts / "attention_scores_fp32.npy"),
            "attention_scores_q16_npy": str(paths.artifacts / "attention_scores_q16.npy"),
            "board_input_csv": str(board_input_csv),
            "board_row_metadata_csv": str(board_meta_csv),
        },
        "board_subset_rationale": (
            "The full N=128/S=1000 run contains 1,536,000 rows. At the measured board replay rate "
            "from v06, a full board pass would take about five hours and produce very large CSVs. "
            "The configured board subset preserves complete attention matrices for the first "
            f"{args.board_samples} selected examples and is used to validate coprocessor behavior."
        ),
    }
    write_json(paths.results / "track1_prepare_summary.json", summary)
    write_track1_audit(paths, summary, board_summary=None)
    print(f"track1_prepare_done,{paths.results / 'track1_prepare_summary.json'}", flush=True)


def run_track1_board(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    input_csv = paths.cache / "workload_b_coprocessor_inputs.csv"
    output_csv = paths.results / "track1_coprocessor_subset_probs.csv"
    if not input_csv.exists():
        raise RuntimeError(f"Missing board input CSV: {input_csv}; run track1-prepare first.")
    cmd = [str(Path(__file__).resolve().parent / "run_workload_b_coprocessor.sh")]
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
    print(f"track1_board_cmd,{' '.join(cmd)}", flush=True)
    print(f"track1_board_input,{input_csv}", flush=True)
    print(f"track1_board_output,{output_csv}", flush=True)
    subprocess.run(cmd, cwd=base.release_root(), env=env, check=True)


def run_track1_finalize(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    summary_path = paths.results / "track1_prepare_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"Missing {summary_path}; run track1-prepare first.")
    summary = read_json(summary_path)
    output_csv = paths.results / "track1_coprocessor_subset_probs.csv"
    if not output_csv.exists():
        raise RuntimeError(f"Missing {output_csv}; run track1-board first.")

    n = int(summary["sequence_length_n"])
    expected_rows = int(summary["attention_rows_board_subset"])
    board_probs, board_stats = base.load_coprocessor_probs(output_csv, expected_rows, n)
    scores = np.load(paths.artifacts / "attention_scores_fp32.npy", mmap_mode="r")
    fp_subset = base.softmax_fp_np(np.asarray(scores[: summary["board_samples"]]).reshape(-1, n)).reshape(board_probs.shape)
    q16_subset = np.load(paths.artifacts / "attention_scores_q16.npy", mmap_mode="r")[: summary["board_samples"]]
    emul_subset = base.compute_q16_softmax_matrix(np.asarray(q16_subset), "hardware", "track1_finalize_hardware_progress")
    divergence = base.l1_stats("coprocessor_board_subset", board_probs, fp_subset)
    emul_diff = np.abs(board_probs.astype(np.int64) - emul_subset.reshape(board_probs.shape).astype(np.int64))
    board_summary = {
        "board_output_csv": str(output_csv),
        "coprocessor_output": board_stats,
        "board_subset_divergence": divergence,
        "board_vs_hls_equivalent": {
            "max_abs_q16_diff": int(emul_diff.max()),
            "mean_abs_q16_diff": float(emul_diff.mean()),
            "nonzero_q16_diff_count": int(np.count_nonzero(emul_diff)),
        },
    }
    summary["board_subset_results"] = board_summary
    write_json(paths.results / "track1_summary.json", summary)
    write_track1_audit(paths, summary, board_summary=board_summary)
    print(f"track1_finalize_done,{paths.results / 'track1_summary.json'}", flush=True)


def write_track1_audit(paths: RunPaths, summary: Dict, board_summary: Dict | None) -> None:
    div = summary["divergence_full_local"]
    tm = summary["task_metrics"]
    lines = [
        "# Workload B Extension Track 1 Audit",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Model: `{summary['model']}`",
        f"- Dataset/task: {summary['dataset']} {summary['split']}, {summary['task']}",
        f"- Architecture: {summary['architecture']['layers']} layers, {summary['architecture']['heads']} heads, hidden {summary['architecture']['hidden_dimension']}, FFN {summary['architecture']['feedforward_dimension']}, {summary['architecture']['normalization']}, {summary['architecture']['activation']}, {summary['architecture']['parameter_count']:,} parameters.",
        f"- Target layer: {summary['selected_layer_prose']} (code index {summary['selected_layer_index']}).",
        f"- Fixed sequence length: N={summary['sequence_length_n']}.",
        f"- Selected examples: {summary['samples']}; full attention rows: {summary['attention_rows_full']}.",
        f"- Board subset examples: {summary['board_samples']}; board subset rows: {summary['attention_rows_board_subset']}.",
        f"- Q16.16 score saturation count: {summary['q16_score_saturation_count']}.",
        "",
        "## Full Local Divergence",
        "",
        f"- Coprocessor-equivalent mean L1: {div['coprocessor_equivalent_mean_l1']:.6f}; p95 {div['coprocessor_equivalent_p95_l1']:.6f}; max {div['coprocessor_equivalent_max_l1']:.6f}.",
        f"- RV32I/M software mean L1: {div['software_mean_l1']:.6f}; p95 {div['software_p95_l1']:.6f}; max {div['software_max_l1']:.6f}.",
        "",
        "## Classifier Metrics",
        "",
        f"- FP accuracy {tm['fp']['accuracy']:.4f}, CE {tm['fp']['cross_entropy_mean']:.6f}.",
        f"- Coprocessor-equivalent accuracy {tm['coprocessor_equivalent']['accuracy']:.4f}, CE {tm['coprocessor_equivalent']['cross_entropy_mean']:.6f}, output KL vs FP {tm['coprocessor_equivalent']['output_kl_mean_vs_fp']:.6e}.",
        f"- Software accuracy {tm['software']['accuracy']:.4f}, CE {tm['software']['cross_entropy_mean']:.6f}, output KL vs FP {tm['software']['output_kl_mean_vs_fp']:.6e}.",
        "",
        "## Board Measurement",
        "",
        f"- Rationale: {summary['board_subset_rationale']}",
    ]
    if board_summary is None:
        lines.append("- Board subset not finalized yet.")
    else:
        bdiv = board_summary["board_subset_divergence"]
        bdiff = board_summary["board_vs_hls_equivalent"]
        lines.extend(
            [
                f"- Board rows measured: {board_summary['coprocessor_output']['rows']}.",
                f"- Board subset coprocessor mean L1: {bdiv['coprocessor_board_subset_mean_l1']:.6f}; p95 {bdiv['coprocessor_board_subset_p95_l1']:.6f}.",
                f"- Board vs HLS-equivalent max Q16.16 difference: {bdiff['max_abs_q16_diff']}.",
                f"- Board vs HLS-equivalent nonzero differences: {bdiff['nonzero_q16_diff_count']}.",
            ]
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "This optional Track 1 run is retained as a classifier-side comparison. The paper release uses the Track 2 DistilGPT2/WikiText-2 workload as the Workload B result.",
        ]
    )
    (paths.results / "track1_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_lm_token_sequences(
    tokenizer,
    dataset_name: str,
    dataset_config: str,
    split: str,
    text_field: str,
    samples: int,
    sequence_length: int,
) -> Tuple[np.ndarray, Dict]:
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    token_stream: List[int] = []
    nonempty = 0
    for row in dataset:
        text = row[text_field].strip()
        if not text:
            continue
        nonempty += 1
        token_stream.extend(tokenizer.encode(text))
        token_stream.append(tokenizer.eos_token_id)
        if len(token_stream) >= samples * sequence_length:
            break
    needed = samples * sequence_length
    if len(token_stream) < needed:
        raise RuntimeError(f"Only collected {len(token_stream)} tokens; need {needed}.")
    arr = np.asarray(token_stream[:needed], dtype=np.int64).reshape(samples, sequence_length)
    stats = {
        "dataset": dataset_name,
        "dataset_config": dataset_config,
        "split": split,
        "text_field": text_field,
        "nonempty_text_rows_used": nonempty,
        "token_count_used": int(needed),
        "sequence_build_rule": "concatenate text rows with EOS separators and chunk into fixed contexts",
    }
    return arr, stats


def causal_softmax_probs_from_scores(scores: torch.Tensor, mode: str) -> torch.Tensor:
    batch, heads, seq_len, _ = scores.shape
    probs = torch.zeros_like(scores)
    for q in range(seq_len):
        row = scores[:, :, q, : q + 1]
        if mode == "fp":
            probs[:, :, q, : q + 1] = torch.nn.functional.softmax(row, dim=-1)
        else:
            row_np = row.detach().cpu().numpy().astype(np.float32)
            q16, _ = base.quantize_rows_q16(row_np)
            path = "software" if mode == "software" else "hardware"
            probs_q16 = base.compute_q16_softmax_matrix(q16, path)
            probs[:, :, q, : q + 1] = torch.from_numpy(probs_q16.astype(np.float32) / base.Q16).to(
                device=scores.device, dtype=scores.dtype
            )
    return probs


@contextmanager
def patched_gpt2_attention(model, layer_index: int, mode: str, capture: List[torch.Tensor] | None = None):
    attn = model.transformer.h[layer_index].attn
    original_forward = attn.forward

    def forward(
        self,
        hidden_states,
        past_key_values=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
        **kwargs,
    ):
        if past_key_values is not None or encoder_hidden_states is not None:
            raise RuntimeError("Track 2 patch expects full-context self-attention with use_cache=False.")
        query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        shape_kv = (*key_states.shape[:-1], -1, self.head_dim)
        key_states = key_states.view(shape_kv).transpose(1, 2)
        value_states = value_states.view(shape_kv).transpose(1, 2)
        shape_q = (*query_states.shape[:-1], -1, self.head_dim)
        query_states = query_states.view(shape_q).transpose(1, 2)
        scaling = getattr(self, "scaling", None)
        if scaling is None:
            scaling = query_states.size(-1) ** -0.5
        scores = torch.matmul(query_states, key_states.transpose(-1, -2)) * scaling
        if attention_mask is not None:
            # This path is intended for fixed unpadded contexts. Causal masking is
            # handled explicitly by valid prefixes below.
            finite_mask = torch.isfinite(attention_mask)
            if not bool(finite_mask.all()):
                raise RuntimeError("Unexpected non-finite attention_mask; use unpadded fixed contexts.")
        if capture is not None:
            capture.append(scores.detach().cpu())
        probs = causal_softmax_probs_from_scores(scores, mode)
        attn_output = torch.matmul(probs, value_states)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        return attn_output, probs if output_attentions else None

    attn.forward = types.MethodType(forward, attn)
    try:
        yield
    finally:
        attn.forward = original_forward


@torch.no_grad()
def run_lm(
    model,
    input_ids: torch.Tensor,
    batch_size: int,
    layer_index: int,
    mode: str,
    collect_logits: bool = True,
) -> Tuple[float, np.ndarray | None]:
    losses: List[float] = []
    token_counts: List[int] = []
    logits_chunks: List[torch.Tensor] = []
    for start in range(0, input_ids.shape[0], batch_size):
        stop = min(start + batch_size, input_ids.shape[0])
        batch = input_ids[start:stop]
        with patched_gpt2_attention(model, layer_index, mode):
            out = model(input_ids=batch, labels=batch, use_cache=False)
        # GPT-2 shifts labels internally, so each sequence contributes N-1 tokens.
        count = int(batch.shape[0] * (batch.shape[1] - 1))
        losses.append(float(out.loss.item()) * count)
        token_counts.append(count)
        if collect_logits:
            logits_chunks.append(out.logits.detach().cpu())
    ce = float(sum(losses) / sum(token_counts))
    logits = torch.cat(logits_chunks, dim=0).numpy().astype(np.float32) if collect_logits else None
    return ce, logits


@torch.no_grad()
def capture_lm_fp(
    model,
    input_ids: torch.Tensor,
    batch_size: int,
    layer_index: int,
    collect_logits: bool = True,
) -> Tuple[float, np.ndarray | None, np.ndarray]:
    captures: List[torch.Tensor] = []
    losses: List[float] = []
    token_counts: List[int] = []
    logits_chunks: List[torch.Tensor] = []
    for start in range(0, input_ids.shape[0], batch_size):
        stop = min(start + batch_size, input_ids.shape[0])
        batch = input_ids[start:stop]
        with patched_gpt2_attention(model, layer_index, "fp", captures):
            out = model(input_ids=batch, labels=batch, use_cache=False)
        count = int(batch.shape[0] * (batch.shape[1] - 1))
        losses.append(float(out.loss.item()) * count)
        token_counts.append(count)
        if collect_logits:
            logits_chunks.append(out.logits.detach().cpu())
    ce = float(sum(losses) / sum(token_counts))
    scores = torch.cat(captures, dim=0).numpy().astype(np.float32)
    logits = torch.cat(logits_chunks, dim=0).numpy().astype(np.float32) if collect_logits else None
    return ce, logits, scores


def causal_l1_stats(scores: np.ndarray, mode: str) -> Dict:
    seq_len = scores.shape[-1]
    vals: List[np.ndarray] = []
    sums: List[np.ndarray] = []
    for q in range(seq_len):
        row = scores[:, :, q, : q + 1]
        fp = base.softmax_fp_np(row.reshape(-1, q + 1))
        q16, _ = base.quantize_rows_q16(row)
        probs_q16 = base.compute_q16_softmax_matrix(q16, mode)
        probs = probs_q16.reshape(-1, q + 1).astype(np.float64) / base.Q16
        vals.append(np.abs(probs - fp).sum(axis=1))
        sums.append(probs.sum(axis=1))
    l1 = np.concatenate(vals)
    prob_sums = np.concatenate(sums)
    return {
        f"{mode}_mean_l1": float(np.mean(l1)),
        f"{mode}_median_l1": float(np.median(l1)),
        f"{mode}_p95_l1": float(np.percentile(l1, 95)),
        f"{mode}_max_l1": float(np.max(l1)),
        f"{mode}_sum_mean": float(np.mean(prob_sums)),
        f"{mode}_sum_min": float(np.min(prob_sums)),
        f"{mode}_sum_max": float(np.max(prob_sums)),
        f"{mode}_valid_rows": int(l1.size),
    }


def export_lm_final_rows(paths: RunPaths, scores: np.ndarray) -> Tuple[Path, Path, int]:
    samples, heads, seq_len, _ = scores.shape
    final_rows = scores[:, :, seq_len - 1, :]
    q16, saturation = base.quantize_rows_q16(final_rows)
    input_path = paths.cache / "track2_final_token_coprocessor_inputs.csv"
    meta_path = paths.artifacts / "track2_final_token_row_metadata.csv"
    input_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with input_path.open("w", newline="", encoding="utf-8") as fin, meta_path.open("w", newline="", encoding="utf-8") as fm:
        win = csv.writer(fin)
        wmeta = csv.writer(fm)
        win.writerow(["row_index", "label_id", *[f"logit_q16_{i}" for i in range(seq_len)]])
        wmeta.writerow(["row_index", "sample_index", "head_index", "query_index"])
        for sample_index in range(samples):
            for head_index in range(heads):
                win.writerow([row_count, 0, *[int(v) for v in q16[sample_index, head_index].tolist()]])
                wmeta.writerow([row_count, sample_index, head_index, seq_len - 1])
                row_count += 1
    return input_path, meta_path, row_count, int(saturation)


def run_track2_prepare(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    paths.mkdirs()
    device = base.select_device(args.device)
    print(f"track2_prepare_device,{device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    model.to(device)

    seqs, dataset_stats = build_lm_token_sequences(
        tokenizer,
        args.dataset,
        args.dataset_config,
        args.split,
        args.text_field,
        args.samples,
        args.sequence_length,
    )
    input_ids = torch.tensor(seqs, dtype=torch.long, device=device)

    ce_fp, logits_fp, scores = capture_lm_fp(
        model,
        input_ids,
        args.batch_size,
        args.layer_index,
        collect_logits=args.save_logit_tensors,
    )
    expected_shape = (args.samples, model.config.n_head, args.sequence_length, args.sequence_length)
    if scores.shape != expected_shape:
        raise RuntimeError(f"Unexpected score tensor shape {scores.shape}, expected {expected_shape}")
    print(f"track2_capture_done,{scores.shape}", flush=True)
    print("track2_l1_software_begin", flush=True)
    sw_l1 = causal_l1_stats(scores, "software")
    print("track2_l1_hardware_begin", flush=True)
    hw_l1 = causal_l1_stats(scores, "hardware")
    print("track2_task_metrics_begin", flush=True)
    ce_sw, logits_sw = run_lm(
        model,
        input_ids,
        args.batch_size,
        args.layer_index,
        "software",
        collect_logits=args.save_logit_tensors,
    )
    ce_hw, logits_hw = run_lm(
        model,
        input_ids,
        args.batch_size,
        args.layer_index,
        "hardware",
        collect_logits=args.save_logit_tensors,
    )

    input_csv, meta_csv, board_rows, final_saturation = export_lm_final_rows(paths, scores)
    np.save(paths.artifacts / "input_ids.npy", seqs)
    np.save(paths.artifacts / "attention_scores_fp32.npy", scores)
    if args.save_logit_tensors:
        np.save(paths.artifacts / "fp_logits.npy", logits_fp)
        np.save(paths.artifacts / "software_logits.npy", logits_sw)
        np.save(paths.artifacts / "hardware_emul_logits.npy", logits_hw)

    summary = {
        "run_id": args.run_id,
        "track": "track2_distilgpt2_lm_perplexity",
        "model": args.model,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "selected_layer_index": args.layer_index,
        "selected_layer_prose": "block 4 of 6",
        "sequence_length_n": args.sequence_length,
        "samples": args.samples,
        "heads": int(model.config.n_head),
        "valid_causal_rows": int(args.samples * model.config.n_head * args.sequence_length),
        "final_token_board_rows": int(board_rows),
        "score_tensor_shape": list(scores.shape),
        "causal_mask_handling": (
            "The patched attention never routes masked future positions. For query q, only the valid prefix "
            "keys 0..q is normalized; masked future entries remain zero in the probability matrix. The board "
            "pilot exports only final-token rows, where the valid prefix length is exactly N=128."
        ),
        "architecture": {
            "model_type": model.config.model_type,
            "layers": int(model.config.n_layer),
            "heads": int(model.config.n_head),
            "hidden_dimension": int(model.config.n_embd),
            "activation": model.config.activation_function,
            "normalization": "LayerNorm",
            "max_position_embeddings": int(model.config.n_positions),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
        },
        "dataset_stats": dataset_stats,
        "divergence_all_valid_prefixes_local": {**sw_l1, **{f"coprocessor_equivalent_{k[len('hardware_'):]}": v for k, v in hw_l1.items()}},
        "task_metrics": {
            "fp": {"cross_entropy": ce_fp, "perplexity": float(np.exp(ce_fp))},
            "software": {"cross_entropy": ce_sw, "perplexity": float(np.exp(ce_sw))},
            "coprocessor_equivalent": {"cross_entropy": ce_hw, "perplexity": float(np.exp(ce_hw))},
        },
        "final_token_q16_saturation_count": final_saturation,
        "artifacts": {
            "input_ids_npy": str(paths.artifacts / "input_ids.npy"),
            "attention_scores_fp32_npy": str(paths.artifacts / "attention_scores_fp32.npy"),
            "board_input_csv": str(input_csv),
            "board_row_metadata_csv": str(meta_csv),
            "logit_tensors_saved": bool(args.save_logit_tensors),
        },
    }
    write_json(paths.results / "track2_prepare_summary.json", summary)
    write_track2_audit(paths, summary, board_summary=None)
    print(f"track2_prepare_done,{paths.results / 'track2_prepare_summary.json'}", flush=True)


def run_track2_board(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    input_csv = paths.cache / "track2_final_token_coprocessor_inputs.csv"
    output_csv = paths.results / "track2_final_token_coprocessor_probs.csv"
    cmd = [str(Path(__file__).resolve().parent / "run_workload_b_coprocessor.sh")]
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
    print(f"track2_board_cmd,{' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=base.release_root(), env=env, check=True)


def run_track2_finalize(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    summary = read_json(paths.results / "track2_prepare_summary.json")
    n = int(summary["sequence_length_n"])
    expected_rows = int(summary["final_token_board_rows"])
    output_csv = paths.results / "track2_final_token_coprocessor_probs.csv"
    board_probs, board_stats = base.load_coprocessor_probs(output_csv, expected_rows, n)
    scores = np.load(paths.artifacts / "attention_scores_fp32.npy", mmap_mode="r")
    final_scores = np.asarray(scores[:, :, n - 1, :])
    fp = base.softmax_fp_np(final_scores.reshape(-1, n))
    q16, _ = base.quantize_rows_q16(final_scores)
    emul = base.compute_q16_softmax_matrix(q16, "hardware", "track2_finalize_hardware_progress").reshape(expected_rows, n)
    board_l1 = base.l1_stats("coprocessor_board_final_token", board_probs, fp)
    diff = np.abs(board_probs.astype(np.int64) - emul.astype(np.int64))
    board_summary = {
        "board_output_csv": str(output_csv),
        "coprocessor_output": board_stats,
        "final_token_board_divergence": board_l1,
        "board_vs_hls_equivalent": {
            "max_abs_q16_diff": int(diff.max()),
            "mean_abs_q16_diff": float(diff.mean()),
            "nonzero_q16_diff_count": int(np.count_nonzero(diff)),
        },
    }
    summary["board_final_token_results"] = board_summary
    write_json(paths.results / "track2_summary.json", summary)
    write_track2_audit(paths, summary, board_summary)
    print(f"track2_finalize_done,{paths.results / 'track2_summary.json'}", flush=True)


def parse_row_lengths(text: str) -> List[int]:
    values: List[int] = []
    for item in text.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        value = int(stripped)
        if value < 1 or value > 256:
            raise ValueError(f"Row length must be in [1, 256], got {value}.")
        values.append(value)
    if not values:
        raise ValueError("At least one row length is required.")
    return values


def parse_full_causal_row_lengths(text: str, seq_len: int) -> List[int]:
    if text.strip().lower() in {"", "all"}:
        return list(range(1, seq_len + 1))
    values: List[int] = []
    for item in text.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        if "-" in stripped:
            lo_text, hi_text = stripped.split("-", 1)
            lo = int(lo_text)
            hi = int(hi_text)
            if hi < lo:
                raise ValueError(f"Invalid row-length range: {stripped}")
            values.extend(range(lo, hi + 1))
        else:
            values.append(int(stripped))
    values = sorted(set(values))
    for value in values:
        if value < 1 or value > seq_len:
            raise ValueError(f"Row length must be in [1, {seq_len}], got {value}.")
    if not values:
        raise ValueError("At least one row length is required.")
    return values


def variable_n_paths(paths: RunPaths, n: int) -> Dict[str, Path]:
    stem = f"track2_varn_n{n}"
    return {
        "input_csv": paths.cache / f"{stem}_coprocessor_inputs.csv",
        "output_csv": paths.results / f"{stem}_coprocessor_probs.csv",
        "metadata_csv": paths.artifacts / f"{stem}_row_metadata.csv",
        "scores_npy": paths.artifacts / f"{stem}_scores_fp32.npy",
    }


def select_variable_n_rows(scores: np.ndarray, n: int, rows_per_n: int) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    samples, heads, seq_len, _ = scores.shape
    if n > seq_len:
        raise ValueError(f"Requested N={n}, but score tensor sequence length is {seq_len}.")
    total_rows = samples * heads
    count = min(rows_per_n, total_rows)
    flat_indices = np.linspace(0, total_rows - 1, num=count, dtype=np.int64)
    selected = np.empty((count, n), dtype=np.float32)
    metadata: List[Tuple[int, int, int, int]] = []
    query_index = n - 1
    for row_index, flat in enumerate(flat_indices.tolist()):
        sample_index = int(flat // heads)
        head_index = int(flat % heads)
        selected[row_index] = scores[sample_index, head_index, query_index, :n]
        metadata.append((row_index, sample_index, head_index, query_index))
    return selected, metadata


def write_variable_n_input(paths: RunPaths, n: int, scores_n: np.ndarray, metadata: List[Tuple[int, int, int, int]]) -> Tuple[Path, Path, Path, int]:
    q16, saturation = base.quantize_rows_q16(scores_n)
    files = variable_n_paths(paths, n)
    files["input_csv"].parent.mkdir(parents=True, exist_ok=True)
    files["metadata_csv"].parent.mkdir(parents=True, exist_ok=True)
    with files["input_csv"].open("w", newline="", encoding="utf-8") as fin, files["metadata_csv"].open("w", newline="", encoding="utf-8") as fm:
        win = csv.writer(fin)
        wmeta = csv.writer(fm)
        win.writerow(["row_index", "label_id", *[f"logit_q16_{i}" for i in range(n)]])
        wmeta.writerow(["row_index", "sample_index", "head_index", "query_index", "row_length_n"])
        for row_index, sample_index, head_index, query_index in metadata:
            win.writerow([row_index, 0, *[int(v) for v in q16[row_index].tolist()]])
            wmeta.writerow([row_index, sample_index, head_index, query_index, n])
    np.save(files["scores_npy"], scores_n.astype(np.float32))
    return files["input_csv"], files["metadata_csv"], files["scores_npy"], int(saturation)


def run_track2_varn_prepare(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    paths.mkdirs()
    row_lengths = parse_row_lengths(args.row_lengths)
    scores_path = paths.artifacts / "attention_scores_fp32.npy"
    if not scores_path.exists():
        raise RuntimeError(f"Missing attention score tensor: {scores_path}; run track2-prepare first.")
    scores = np.load(scores_path, mmap_mode="r")
    per_n: Dict[str, Dict] = {}
    for n in row_lengths:
        scores_n, metadata = select_variable_n_rows(scores, n, args.rows_per_n)
        input_csv, metadata_csv, scores_npy, saturation = write_variable_n_input(paths, n, scores_n, metadata)
        q16, _ = base.quantize_rows_q16(scores_n)
        fp = base.softmax_fp_np(scores_n.reshape(-1, n))
        emul = base.compute_q16_softmax_matrix(q16, "hardware")
        local_l1 = base.l1_stats("local_coprocessor_equivalent", emul, fp)
        per_n[str(n)] = {
            "row_length_n": n,
            "rows": int(scores_n.shape[0]),
            "q16_saturation_count": saturation,
            "input_csv": str(input_csv),
            "metadata_csv": str(metadata_csv),
            "scores_fp32_npy": str(scores_npy),
            "local_coprocessor_equivalent_l1": local_l1,
        }
        print(f"track2_varn_prepare_n,{n},{scores_n.shape[0]},{input_csv}", flush=True)
    summary = {
        "run_id": args.run_id,
        "source_prepare_summary": str(paths.results / "track2_prepare_summary.json"),
        "source_attention_scores": str(scores_path),
        "row_lengths": row_lengths,
        "rows_per_n_requested": args.rows_per_n,
        "per_n": per_n,
    }
    write_json(paths.results / "track2_variable_n_prepare_summary.json", summary)
    print(f"track2_varn_prepare_done,{paths.results / 'track2_variable_n_prepare_summary.json'}", flush=True)


def run_track2_varn_board(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    summary_path = paths.results / "track2_variable_n_prepare_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"Missing variable-N prepare summary: {summary_path}; run track2-varn-prepare first.")
    summary = read_json(summary_path)
    row_lengths = parse_row_lengths(args.row_lengths) if args.row_lengths else [int(n) for n in summary["row_lengths"]]
    board_runs: Dict[str, Dict] = {}
    for index, n in enumerate(row_lengths):
        entry = summary["per_n"][str(n)]
        output_csv = variable_n_paths(paths, n)["output_csv"]
        cmd = [str(Path(__file__).resolve().parent / "run_workload_b_coprocessor.sh")]
        if args.max_rows:
            cmd.extend(["--max-samples", str(args.max_rows)])
        if args.skip_fpga or (args.reuse_after_first and index > 0):
            cmd.append("--skip-fpga")
        if args.skip_ps_init or (args.reuse_after_first and index > 0):
            cmd.append("--skip-ps-init")
        env = os.environ.copy()
        env["WORKLOAD_B_N"] = str(n)
        env["WORKLOAD_B_INPUT_CSV"] = entry["input_csv"]
        env["WORKLOAD_B_OUTPUT_CSV"] = str(output_csv)
        print(f"track2_varn_board_cmd_n,{n},{' '.join(cmd)}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, cwd=base.release_root(), env=env, check=True)
        elapsed = time.time() - t0
        board_runs[str(n)] = {
            "row_length_n": n,
            "output_csv": str(output_csv),
            "elapsed_seconds": elapsed,
        }
        print(f"track2_varn_board_done_n,{n},{elapsed:.3f},{output_csv}", flush=True)
    write_json(paths.results / "track2_variable_n_board_runs.json", {"run_id": args.run_id, "per_n": board_runs})
    print(f"track2_varn_board_done,{paths.results / 'track2_variable_n_board_runs.json'}", flush=True)


def run_track2_varn_finalize(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    prepare = read_json(paths.results / "track2_variable_n_prepare_summary.json")
    board_runs_path = paths.results / "track2_variable_n_board_runs.json"
    board_runs = read_json(board_runs_path)["per_n"] if board_runs_path.exists() else {}
    per_n: Dict[str, Dict] = {}
    total_rows = 0
    total_nonzero = 0
    max_abs = 0
    for n_text in prepare["row_lengths"]:
        n = int(n_text)
        entry = prepare["per_n"][str(n)]
        expected_rows = int(entry["rows"])
        output_csv = Path(board_runs.get(str(n), {}).get("output_csv", variable_n_paths(paths, n)["output_csv"]))
        scores_n = np.load(entry["scores_fp32_npy"])
        board_probs, board_stats = base.load_coprocessor_probs(output_csv, expected_rows, n)
        fp = base.softmax_fp_np(scores_n.reshape(-1, n))
        q16, _ = base.quantize_rows_q16(scores_n)
        emul = base.compute_q16_softmax_matrix(q16, "hardware").reshape(expected_rows, n)
        diff = np.abs(board_probs.astype(np.int64) - emul.astype(np.int64))
        board_l1 = base.l1_stats("board", board_probs, fp)
        nonzero = int(np.count_nonzero(diff))
        this_max = int(diff.max())
        total_rows += expected_rows
        total_nonzero += nonzero
        max_abs = max(max_abs, this_max)
        per_n[str(n)] = {
            "row_length_n": n,
            "rows": expected_rows,
            "board_output_csv": str(output_csv),
            "board_elapsed_seconds": board_runs.get(str(n), {}).get("elapsed_seconds"),
            "coprocessor_output": board_stats,
            "board_l1_vs_fp": board_l1,
            "board_vs_hls_equivalent": {
                "max_abs_q16_diff": this_max,
                "mean_abs_q16_diff": float(diff.mean()),
                "nonzero_q16_diff_count": nonzero,
            },
        }
        print(f"track2_varn_finalize_n,{n},{expected_rows},{this_max},{nonzero}", flush=True)
    aggregate = {
        "row_lengths": [int(n) for n in prepare["row_lengths"]],
        "total_rows": total_rows,
        "max_abs_q16_diff": max_abs,
        "nonzero_q16_diff_count": total_nonzero,
        "all_bit_exact": bool(max_abs == 0 and total_nonzero == 0),
    }
    summary = {
        "run_id": args.run_id,
        "prepare_summary": str(paths.results / "track2_variable_n_prepare_summary.json"),
        "board_runs": str(board_runs_path),
        "aggregate": aggregate,
        "per_n": per_n,
    }
    write_json(paths.results / "track2_variable_n_summary.json", summary)
    write_track2_varn_audit(paths, summary)
    print(f"track2_varn_finalize_done,{paths.results / 'track2_variable_n_summary.json'}", flush=True)


def write_track2_varn_audit(paths: RunPaths, summary: Dict) -> None:
    lines = [
        "# Track 2 Variable-N Board Validation Audit",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Row lengths: {summary['aggregate']['row_lengths']}",
        f"- Total board rows: {summary['aggregate']['total_rows']}",
        f"- Aggregate max_abs_q16_diff: {summary['aggregate']['max_abs_q16_diff']}",
        f"- Aggregate nonzero_q16_diff_count: {summary['aggregate']['nonzero_q16_diff_count']}",
        f"- All sampled rows bit-exact: {summary['aggregate']['all_bit_exact']}",
        "",
        "| N | Rows | Cycles min/mean/max | Sum min/mean/max | L1 mean/median/p95/max | max_abs_q16_diff | nonzero_q16_diff_count |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in summary["aggregate"]["row_lengths"]:
        entry = summary["per_n"][str(n)]
        stats = entry["coprocessor_output"]
        l1 = entry["board_l1_vs_fp"]
        diff = entry["board_vs_hls_equivalent"]
        lines.append(
            "| "
            f"{n} | {entry['rows']} | "
            f"{stats['cycles_min']}/{stats['cycles_mean']:.3f}/{stats['cycles_max']} | "
            f"{stats['sum_prob_min']:.6f}/{stats['sum_prob_mean']:.6f}/{stats['sum_prob_max']:.6f} | "
            f"{l1['board_mean_l1']:.6f}/{l1['board_median_l1']:.6f}/{l1['board_p95_l1']:.6f}/{l1['board_max_l1']:.6f} | "
            f"{diff['max_abs_q16_diff']} | {diff['nonzero_q16_diff_count']} |"
        )
    lines.extend(
        [
            "",
            "These rows are real DistilGPT2/WikiText-2 attention-score rows sampled from the existing 1000-context capture, not synthetic logits.",
            "Each board output was compared against the local matched PWL+reciprocal coprocessor-equivalent Q16.16 model.",
        ]
    )
    (paths.results / "track2_variable_n_board_validation_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def full_causal_paths(paths: RunPaths, n: int) -> Dict[str, Path]:
    stem = f"track2_full_causal_n{n:03d}"
    return {
        "input_csv": paths.cache / f"{stem}_coprocessor_inputs.csv",
        "output_csv": paths.results / f"{stem}_coprocessor_probs.csv",
        "log": paths.results / f"{stem}_board.log",
    }


def export_full_causal_input(paths: RunPaths, scores: np.ndarray, n: int, force: bool = False) -> Dict:
    files = full_causal_paths(paths, n)
    files["input_csv"].parent.mkdir(parents=True, exist_ok=True)
    samples, heads, seq_len, _ = scores.shape
    if n < 1 or n > seq_len:
        raise ValueError(f"Row length N={n} outside score tensor sequence length {seq_len}.")
    rows = samples * heads
    if files["input_csv"].exists() and not force:
        return {
            "row_length_n": n,
            "rows": rows,
            "query_index": n - 1,
            "input_csv": str(files["input_csv"]),
            "q16_saturation_count": None,
            "regenerated": False,
            "row_index_mapping": "row_index = sample_index * heads + head_index",
        }

    scores_n = np.asarray(scores[:, :, n - 1, :n])
    q16, saturation = base.quantize_rows_q16(scores_n)
    flat = q16.reshape(rows, n)
    with files["input_csv"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "label_id", *[f"logit_q16_{i}" for i in range(n)]])
        for row_index, row in enumerate(flat):
            writer.writerow([row_index, 0, *[int(v) for v in row.tolist()]])
    return {
        "row_length_n": n,
        "rows": rows,
        "query_index": n - 1,
        "input_csv": str(files["input_csv"]),
        "q16_saturation_count": int(saturation),
        "regenerated": True,
        "row_index_mapping": "row_index = sample_index * heads + head_index",
    }


def count_csv_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        return max(sum(1 for _ in f) - 1, 0)


def run_track2_full_causal_prepare(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    paths.mkdirs()
    scores_path = paths.artifacts / "attention_scores_fp32.npy"
    if not scores_path.exists():
        raise RuntimeError(
            f"Missing attention score tensor: {scores_path}. Run track2-prepare first or restore the local generated artifact."
        )
    scores = np.load(scores_path, mmap_mode="r")
    samples, heads, seq_len, _ = scores.shape
    row_lengths = parse_full_causal_row_lengths(args.row_lengths, seq_len)
    per_n: Dict[str, Dict] = {}
    t0 = time.time()
    for n in row_lengths:
        entry = export_full_causal_input(paths, scores, n, force=args.force)
        per_n[str(n)] = entry
        elapsed = time.time() - t0
        print(
            f"track2_full_causal_prepare_n,{n},{entry['rows']},{entry['regenerated']},{elapsed:.1f},{entry['input_csv']}",
            flush=True,
        )
    summary = {
        "run_id": args.run_id,
        "mode": "full_causal_board_replay",
        "source_attention_scores": str(scores_path),
        "score_tensor_shape": [int(v) for v in scores.shape],
        "samples": int(samples),
        "heads": int(heads),
        "sequence_length_n": int(seq_len),
        "row_lengths": row_lengths,
        "rows_per_length": int(samples * heads),
        "total_rows": int(sum(per_n[str(n)]["rows"] for n in row_lengths)),
        "per_n": per_n,
    }
    write_json(paths.results / "track2_full_causal_prepare_summary.json", summary)
    print(f"track2_full_causal_prepare_done,{summary['total_rows']},{paths.results / 'track2_full_causal_prepare_summary.json'}", flush=True)


def run_track2_full_causal_board(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    summary_path = paths.results / "track2_full_causal_prepare_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"Missing full-causal prepare summary: {summary_path}; run track2-full-causal-prepare first.")
    prepare = read_json(summary_path)
    row_lengths = parse_full_causal_row_lengths(args.row_lengths, int(prepare["sequence_length_n"])) if args.row_lengths else [
        int(n) for n in prepare["row_lengths"]
    ]
    board_runs_path = paths.results / "track2_full_causal_board_runs.json"
    if board_runs_path.exists() and args.resume:
        board_runs = read_json(board_runs_path).get("per_n", {})
    else:
        board_runs = {}

    for index, n in enumerate(row_lengths):
        entry = prepare["per_n"][str(n)]
        expected_rows = int(entry["rows"])
        files = full_causal_paths(paths, n)
        if args.resume and files["output_csv"].exists():
            observed_rows = count_csv_data_rows(files["output_csv"])
            if observed_rows == expected_rows:
                print(f"track2_full_causal_board_skip_n,{n},{observed_rows},{files['output_csv']}", flush=True)
                board_runs[str(n)] = {
                    "row_length_n": n,
                    "output_csv": str(files["output_csv"]),
                    "log": str(files["log"]),
                    "elapsed_seconds": board_runs.get(str(n), {}).get("elapsed_seconds"),
                    "skipped_existing": True,
                }
                continue
            print(f"track2_full_causal_board_rerun_n,{n},{observed_rows},{expected_rows}", flush=True)

        cmd = [str(Path(__file__).resolve().parent / "run_workload_b_coprocessor.sh")]
        if args.max_rows:
            cmd.extend(["--max-samples", str(args.max_rows)])
        if args.skip_fpga or (args.reuse_after_first and index > 0):
            cmd.append("--skip-fpga")
        if args.skip_ps_init or (args.reuse_after_first and index > 0):
            cmd.append("--skip-ps-init")
        env = os.environ.copy()
        env["WORKLOAD_B_N"] = str(n)
        env["WORKLOAD_B_INPUT_CSV"] = entry["input_csv"]
        env["WORKLOAD_B_OUTPUT_CSV"] = str(files["output_csv"])
        files["log"].parent.mkdir(parents=True, exist_ok=True)
        print(f"track2_full_causal_board_cmd_n,{n},{' '.join(cmd)}", flush=True)
        t0 = time.time()
        with files["log"].open("w", encoding="utf-8") as log:
            log.write(f"cmd,{','.join(cmd)}\n")
            log.flush()
            subprocess.run(cmd, cwd=base.release_root(), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        elapsed = time.time() - t0
        board_runs[str(n)] = {
            "row_length_n": n,
            "output_csv": str(files["output_csv"]),
            "log": str(files["log"]),
            "elapsed_seconds": elapsed,
            "skipped_existing": False,
        }
        write_json(board_runs_path, {"run_id": args.run_id, "per_n": board_runs})
        print(f"track2_full_causal_board_done_n,{n},{expected_rows},{elapsed:.3f},{files['output_csv']}", flush=True)
    write_json(board_runs_path, {"run_id": args.run_id, "per_n": board_runs})
    print(f"track2_full_causal_board_done,{board_runs_path}", flush=True)


def run_track2_full_causal_finalize(args: argparse.Namespace) -> None:
    paths = RunPaths.make(args.run_id)
    prepare = read_json(paths.results / "track2_full_causal_prepare_summary.json")
    board_runs_path = paths.results / "track2_full_causal_board_runs.json"
    board_runs = read_json(board_runs_path)["per_n"] if board_runs_path.exists() else {}
    scores = np.load(paths.artifacts / "attention_scores_fp32.npy", mmap_mode="r")
    row_lengths = parse_full_causal_row_lengths(args.row_lengths, int(prepare["sequence_length_n"])) if args.row_lengths else [
        int(n) for n in prepare["row_lengths"]
    ]

    per_n: Dict[str, Dict] = {}
    l1_parts: List[np.ndarray] = []
    total_rows = 0
    total_nonzero = 0
    max_abs = 0
    weighted_cycle_sum = 0.0
    weighted_sum_prob = 0.0
    sum_prob_min = float("inf")
    sum_prob_max = float("-inf")
    total_elapsed = 0.0

    for n in row_lengths:
        expected_rows = int(prepare["per_n"][str(n)]["rows"])
        files = full_causal_paths(paths, n)
        output_csv = Path(board_runs.get(str(n), {}).get("output_csv", files["output_csv"]))
        board_probs, board_stats = base.load_coprocessor_probs(output_csv, expected_rows, n)
        scores_n = np.asarray(scores[:, :, n - 1, :n])
        fp = base.softmax_fp_np(scores_n.reshape(-1, n))
        q16, _ = base.quantize_rows_q16(scores_n)
        emul = base.compute_q16_softmax_matrix(q16, "hardware", f"track2_full_causal_finalize_hardware_n{n}").reshape(expected_rows, n)
        diff = np.abs(board_probs.astype(np.int64) - emul.astype(np.int64))
        l1 = np.abs(board_probs.astype(np.float64) / base.Q16 - fp).sum(axis=1)
        nonzero = int(np.count_nonzero(diff))
        this_max = int(diff.max())
        elapsed = board_runs.get(str(n), {}).get("elapsed_seconds")
        total_rows += expected_rows
        total_nonzero += nonzero
        max_abs = max(max_abs, this_max)
        weighted_cycle_sum += float(board_stats["cycles_mean"]) * expected_rows
        weighted_sum_prob += float(board_stats["sum_prob_mean"]) * expected_rows
        sum_prob_min = min(sum_prob_min, float(board_stats["sum_prob_min"]))
        sum_prob_max = max(sum_prob_max, float(board_stats["sum_prob_max"]))
        total_elapsed += float(elapsed or 0.0)
        l1_parts.append(l1.astype(np.float32))
        per_n[str(n)] = {
            "row_length_n": n,
            "rows": expected_rows,
            "board_output_csv": str(output_csv),
            "board_log": board_runs.get(str(n), {}).get("log", str(files["log"])),
            "board_elapsed_seconds": elapsed,
            "coprocessor_output": board_stats,
            "board_l1_vs_fp": {
                "mean_l1": float(np.mean(l1)),
                "median_l1": float(np.median(l1)),
                "p95_l1": float(np.percentile(l1, 95)),
                "max_l1": float(np.max(l1)),
            },
            "board_vs_matched_pwl_recip": {
                "max_abs_q16_diff": this_max,
                "mean_abs_q16_diff": float(diff.mean()),
                "nonzero_q16_diff_count": nonzero,
            },
        }
        print(f"track2_full_causal_finalize_n,{n},{expected_rows},{this_max},{nonzero}", flush=True)

    all_l1 = np.concatenate(l1_parts) if l1_parts else np.asarray([], dtype=np.float32)
    aggregate = {
        "row_lengths": row_lengths,
        "total_rows": total_rows,
        "expected_full_causal_rows": int(prepare["samples"] * prepare["heads"] * prepare["sequence_length_n"]),
        "full_causal_coverage": bool(total_rows == int(prepare["samples"] * prepare["heads"] * prepare["sequence_length_n"])),
        "max_abs_q16_diff_vs_matched_pwl_recip": max_abs,
        "nonzero_q16_diff_count_vs_matched_pwl_recip": total_nonzero,
        "all_bit_exact_vs_matched_pwl_recip": bool(max_abs == 0 and total_nonzero == 0),
        "board_mean_l1_vs_fp": float(np.mean(all_l1)) if all_l1.size else None,
        "board_median_l1_vs_fp": float(np.median(all_l1)) if all_l1.size else None,
        "board_p95_l1_vs_fp": float(np.percentile(all_l1, 95)) if all_l1.size else None,
        "board_max_l1_vs_fp": float(np.max(all_l1)) if all_l1.size else None,
        "cycles_weighted_mean": float(weighted_cycle_sum / total_rows) if total_rows else None,
        "sum_prob_weighted_mean": float(weighted_sum_prob / total_rows) if total_rows else None,
        "sum_prob_min": sum_prob_min if total_rows else None,
        "sum_prob_max": sum_prob_max if total_rows else None,
        "board_elapsed_seconds_sum": total_elapsed,
    }
    summary = {
        "run_id": args.run_id,
        "prepare_summary": str(paths.results / "track2_full_causal_prepare_summary.json"),
        "board_runs": str(board_runs_path),
        "aggregate": aggregate,
        "per_n": per_n,
    }
    write_json(paths.results / "track2_full_causal_summary.json", summary)
    write_track2_full_causal_audit(paths, summary)
    print(f"track2_full_causal_finalize_done,{paths.results / 'track2_full_causal_summary.json'}", flush=True)


def write_track2_full_causal_audit(paths: RunPaths, summary: Dict) -> None:
    agg = summary["aggregate"]
    lines = [
        "# Track 2 Full-Causal Board Replay Audit",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Total board rows: {agg['total_rows']}",
        f"- Expected full causal rows: {agg['expected_full_causal_rows']}",
        f"- Full causal coverage: {agg['full_causal_coverage']}",
        f"- max_abs_q16_diff vs matched PWL+reciprocal: {agg['max_abs_q16_diff_vs_matched_pwl_recip']}",
        f"- nonzero_q16_diff_count vs matched PWL+reciprocal: {agg['nonzero_q16_diff_count_vs_matched_pwl_recip']}",
        f"- All board rows bit-exact vs matched PWL+reciprocal: {agg['all_bit_exact_vs_matched_pwl_recip']}",
        f"- Board mean/median/p95/max L1 vs FP: {agg['board_mean_l1_vs_fp']:.6f} / {agg['board_median_l1_vs_fp']:.6f} / {agg['board_p95_l1_vs_fp']:.6f} / {agg['board_max_l1_vs_fp']:.6f}",
        f"- Weighted mean cycles per row: {agg['cycles_weighted_mean']:.3f}",
        f"- Probability-sum min/mean/max: {agg['sum_prob_min']:.6f} / {agg['sum_prob_weighted_mean']:.6f} / {agg['sum_prob_max']:.6f}",
        f"- Sum of per-N board elapsed seconds: {agg['board_elapsed_seconds_sum']:.3f}",
        "",
        "Rows are grouped by causal row length. For each N, every one of the 1000 contexts and 12 heads is replayed on the board, so each row length has 12,000 board rows.",
        "Within each N group, `row_index = sample_index * 12 + head_index` and `query_index = N - 1`.",
        "",
        "## Per-N Summary",
        "",
        "| N | Rows | Cycles min/mean/max | Sum min/mean/max | L1 mean/p95/max | max_abs_q16_diff | nonzero_q16_diff_count |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in agg["row_lengths"]:
        entry = summary["per_n"][str(n)]
        stats = entry["coprocessor_output"]
        l1 = entry["board_l1_vs_fp"]
        diff = entry["board_vs_matched_pwl_recip"]
        lines.append(
            "| "
            f"{n} | {entry['rows']} | "
            f"{stats['cycles_min']}/{stats['cycles_mean']:.3f}/{stats['cycles_max']} | "
            f"{stats['sum_prob_min']:.6f}/{stats['sum_prob_mean']:.6f}/{stats['sum_prob_max']:.6f} | "
            f"{l1['mean_l1']:.6f}/{l1['p95_l1']:.6f}/{l1['max_l1']:.6f} | "
            f"{diff['max_abs_q16_diff']} | {diff['nonzero_q16_diff_count']} |"
        )
    (paths.results / "track2_full_causal_board_replay_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_track2_audit(paths: RunPaths, summary: Dict, board_summary: Dict | None) -> None:
    div = summary["divergence_all_valid_prefixes_local"]
    tm = summary["task_metrics"]
    lines = [
        "# Workload B Extension Track 2 Audit",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Model: `{summary['model']}`",
        f"- Dataset: {summary['dataset']} / {summary['dataset_config']} / {summary['split']}",
        f"- Architecture: {summary['architecture']['layers']} layers, {summary['architecture']['heads']} heads, hidden {summary['architecture']['hidden_dimension']}, {summary['architecture']['normalization']}, {summary['architecture']['activation']}, {summary['architecture']['parameter_count']:,} parameters.",
        f"- Target layer: {summary['selected_layer_prose']} (code index {summary['selected_layer_index']}).",
        f"- Fixed context length: N={summary['sequence_length_n']}; samples: {summary['samples']}.",
        f"- Causal mask handling: {summary['causal_mask_handling']}",
        "",
        "## All Valid Causal Prefixes, Local",
        "",
        f"- Coprocessor-equivalent mean L1: {div['coprocessor_equivalent_mean_l1']:.6f}; p95 {div['coprocessor_equivalent_p95_l1']:.6f}.",
        f"- RV32I/M software mean L1: {div['software_mean_l1']:.6f}; p95 {div['software_p95_l1']:.6f}.",
        "",
        "## Language-Model Task Metric",
        "",
        f"- FP CE {tm['fp']['cross_entropy']:.6f}, perplexity {tm['fp']['perplexity']:.3f}.",
        f"- Coprocessor-equivalent CE {tm['coprocessor_equivalent']['cross_entropy']:.6f}, perplexity {tm['coprocessor_equivalent']['perplexity']:.3f}.",
        f"- Software CE {tm['software']['cross_entropy']:.6f}, perplexity {tm['software']['perplexity']:.3f}.",
        "",
        "## Board Measurement",
        "",
        f"- Board pilot uses final-token rows only; row length is exactly N={summary['sequence_length_n']}.",
    ]
    if board_summary is None:
        lines.append("- Board final-token run not finalized yet.")
    else:
        bdiv = board_summary["final_token_board_divergence"]
        bdiff = board_summary["board_vs_hls_equivalent"]
        lines.extend(
            [
                f"- Board rows measured: {board_summary['coprocessor_output']['rows']}.",
                f"- Board final-token coprocessor mean L1: {bdiv['coprocessor_board_final_token_mean_l1']:.6f}; p95 {bdiv['coprocessor_board_final_token_p95_l1']:.6f}.",
                f"- Board vs HLS-equivalent max Q16.16 difference: {bdiff['max_abs_q16_diff']}.",
                f"- Board vs HLS-equivalent nonzero differences: {bdiff['nonzero_q16_diff_count']}.",
            ]
        )
    (paths.results / "track2_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("track1-prepare", help="Run IMDB DistilBERT N=128 local metrics and export board subset.")
    p1.add_argument("--run-id", default=DEFAULT_TRACK1_RUN_ID)
    p1.add_argument("--model", default="lvwerra/distilbert-imdb")
    p1.add_argument("--dataset", default="imdb")
    p1.add_argument("--split", default="test")
    p1.add_argument("--text-field", default="text")
    p1.add_argument("--label-field", default="label")
    p1.add_argument("--samples", type=int, default=1000)
    p1.add_argument("--board-samples", type=int, default=100)
    p1.add_argument("--sequence-length", type=int, default=128)
    p1.add_argument("--layer-index", type=int, default=3)
    p1.add_argument("--batch-size", type=int, default=8)
    p1.add_argument("--device", default="auto")
    p1.add_argument("--save-prob-tensors", action="store_true")
    p1.set_defaults(func=run_track1_prepare)

    p2 = sub.add_parser("track1-board", help="Run the exported Track 1 board subset.")
    p2.add_argument("--run-id", default=DEFAULT_TRACK1_RUN_ID)
    p2.add_argument("--sequence-length", type=int, default=128)
    p2.add_argument("--max-rows", type=int, default=0)
    p2.add_argument("--skip-fpga", action="store_true")
    p2.add_argument("--skip-ps-init", action="store_true")
    p2.set_defaults(func=run_track1_board)

    p3 = sub.add_parser("track1-finalize", help="Finalize Track 1 board subset metrics.")
    p3.add_argument("--run-id", default=DEFAULT_TRACK1_RUN_ID)
    p3.set_defaults(func=run_track1_finalize)

    p4 = sub.add_parser("track2-prepare", help="Run DistilGPT2 N=128 perplexity pilot and export final-token rows.")
    p4.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p4.add_argument("--model", default="distilgpt2")
    p4.add_argument("--dataset", default="wikitext")
    p4.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p4.add_argument("--split", default="test")
    p4.add_argument("--text-field", default="text")
    p4.add_argument("--samples", type=int, default=100)
    p4.add_argument("--sequence-length", type=int, default=128)
    p4.add_argument("--layer-index", type=int, default=3)
    p4.add_argument("--batch-size", type=int, default=4)
    p4.add_argument("--device", default="auto")
    p4.add_argument("--save-logit-tensors", action="store_true")
    p4.set_defaults(func=run_track2_prepare)

    p5 = sub.add_parser("track2-board", help="Run Track 2 final-token board rows.")
    p5.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p5.add_argument("--sequence-length", type=int, default=128)
    p5.add_argument("--max-rows", type=int, default=0)
    p5.add_argument("--skip-fpga", action="store_true")
    p5.add_argument("--skip-ps-init", action="store_true")
    p5.set_defaults(func=run_track2_board)

    p6 = sub.add_parser("track2-finalize", help="Finalize Track 2 final-token board metrics.")
    p6.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p6.set_defaults(func=run_track2_finalize)

    p7 = sub.add_parser("track2-varn-prepare", help="Export sampled real Track 2 causal rows for variable-N board validation.")
    p7.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p7.add_argument("--row-lengths", default="1,2,4,8,16,32,64,128")
    p7.add_argument("--rows-per-n", type=int, default=100)
    p7.set_defaults(func=run_track2_varn_prepare)

    p8 = sub.add_parser("track2-varn-board", help="Run sampled variable-N Track 2 causal rows on the board.")
    p8.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p8.add_argument("--row-lengths", default="")
    p8.add_argument("--max-rows", type=int, default=0)
    p8.add_argument("--skip-fpga", action="store_true")
    p8.add_argument("--skip-ps-init", action="store_true")
    p8.add_argument("--reuse-after-first", action="store_true")
    p8.set_defaults(func=run_track2_varn_board)

    p9 = sub.add_parser("track2-varn-finalize", help="Finalize sampled variable-N Track 2 board metrics.")
    p9.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p9.set_defaults(func=run_track2_varn_finalize)

    p10 = sub.add_parser("track2-full-causal-prepare", help="Export every Track 2 causal row grouped by row length.")
    p10.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p10.add_argument("--row-lengths", default="all", help="Comma/range list such as '1-128', or 'all'.")
    p10.add_argument("--force", action="store_true", help="Regenerate existing input CSVs.")
    p10.set_defaults(func=run_track2_full_causal_prepare)

    p11 = sub.add_parser("track2-full-causal-board", help="Replay every prepared Track 2 causal row on the PYNQ-Z1.")
    p11.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p11.add_argument("--row-lengths", default="", help="Optional comma/range subset; default uses prepared row lengths.")
    p11.add_argument("--max-rows", type=int, default=0)
    p11.add_argument("--skip-fpga", action="store_true")
    p11.add_argument("--skip-ps-init", action="store_true")
    p11.add_argument("--reuse-after-first", action="store_true")
    p11.add_argument("--resume", action="store_true")
    p11.set_defaults(func=run_track2_full_causal_board)

    p12 = sub.add_parser("track2-full-causal-finalize", help="Finalize full-causal Track 2 board replay metrics.")
    p12.add_argument("--run-id", default=DEFAULT_TRACK2_RUN_ID)
    p12.add_argument("--row-lengths", default="", help="Optional comma/range subset; default uses prepared row lengths.")
    p12.set_defaults(func=run_track2_full_causal_finalize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
