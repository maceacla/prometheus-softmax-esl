#!/usr/bin/env python3
"""Workload A setup for the Prometheus Softmax ESL paper.

This script stages Google Speech Commands V2, trains a compact DS-CNN keyword
spotter, and exports the pre-Softmax logits needed for the confidence-threshold
experiment. It intentionally uses only PyTorch, NumPy, SciPy, and Matplotlib so
it can run in the current Prometheus environment without TensorFlow, torchaudio,
or librosa.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io.wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DATASET_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
ARCHIVE_NAME = "speech_commands_v0.02.tar.gz"
DATASET_DIRNAME = "speech_commands_v0.02"
Q16 = 1 << 16

LABELS_35 = [
    "backward",
    "bed",
    "bird",
    "cat",
    "dog",
    "down",
    "eight",
    "five",
    "follow",
    "forward",
    "four",
    "go",
    "happy",
    "house",
    "learn",
    "left",
    "marvin",
    "nine",
    "no",
    "off",
    "on",
    "one",
    "right",
    "seven",
    "sheila",
    "six",
    "stop",
    "three",
    "tree",
    "two",
    "up",
    "visual",
    "wow",
    "yes",
    "zero",
]


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    clip_samples: int = 16000
    window_ms: float = 30.0
    hop_ms: float = 20.0
    n_fft: int = 512
    n_mels: int = 40
    f_min: float = 20.0
    f_max: float = 7600.0
    log_eps: float = 1.0e-6

    @property
    def window_samples(self) -> int:
        return int(round(self.sample_rate * self.window_ms / 1000.0))

    @property
    def hop_samples(self) -> int:
        return int(round(self.sample_rate * self.hop_ms / 1000.0))

    @property
    def frame_count(self) -> int:
        return 1 + (self.clip_samples - self.window_samples) // self.hop_samples


@dataclass
class ManifestRow:
    relpath: str
    label: str
    label_id: int
    split: str


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def classifier_root_from_script() -> Path:
    return Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_dataset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / ARCHIVE_NAME
    if archive.exists() and archive.stat().st_size > 0:
        print(f"download_skip,{archive},{archive.stat().st_size}")
        return archive

    tmp = archive.with_suffix(".tmp")
    print(f"download_begin,{DATASET_URL},{archive}")
    urllib.request.urlretrieve(DATASET_URL, tmp)
    tmp.rename(archive)
    print(f"download_done,{archive},{archive.stat().st_size},{sha256_file(archive)}")
    return archive


def extract_dataset(data_dir: Path) -> Path:
    archive = data_dir / ARCHIVE_NAME
    if not archive.exists():
        archive = download_dataset(data_dir)

    dataset_root = data_dir / DATASET_DIRNAME
    validation_list = dataset_root / "validation_list.txt"
    testing_list = dataset_root / "testing_list.txt"
    if validation_list.exists() and testing_list.exists():
        print(f"extract_skip,{dataset_root}")
        return dataset_root

    dataset_root.mkdir(parents=True, exist_ok=True)
    print(f"extract_begin,{archive},{dataset_root}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dataset_root)
    print(f"extract_done,{dataset_root}")
    return dataset_root


def read_split_list(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def build_manifest(dataset_root: Path, out_csv: Path, limit_per_class: int | None = None) -> List[ManifestRow]:
    validation = read_split_list(dataset_root / "validation_list.txt")
    testing = read_split_list(dataset_root / "testing_list.txt")
    label_to_id = {label: i for i, label in enumerate(LABELS_35)}
    rows: List[ManifestRow] = []

    for label in LABELS_35:
        label_dir = dataset_root / label
        wavs = sorted(label_dir.glob("*.wav"))
        if limit_per_class is not None:
            wavs = wavs[:limit_per_class]
        for wav in wavs:
            rel = f"{label}/{wav.name}"
            split = "validation" if rel in validation else "test" if rel in testing else "train"
            rows.append(ManifestRow(rel, label, label_to_id[label], split))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "label", "label_id", "split"])
        for r in rows:
            w.writerow([r.relpath, r.label, r.label_id, r.split])

    counts: Dict[str, Dict[str, int]] = {}
    for split in ["train", "validation", "test"]:
        split_rows = [r for r in rows if r.split == split]
        counts[split] = {
            "samples": len(split_rows),
            "classes": len({r.label for r in split_rows}),
        }
    print(f"manifest_written,{out_csv},{len(rows)},{json.dumps(counts, sort_keys=True)}")
    return rows


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(cfg: FeatureConfig) -> np.ndarray:
    mel_min = hz_to_mel(cfg.f_min)
    mel_max = hz_to_mel(cfg.f_max)
    mel_points = np.linspace(mel_min, mel_max, cfg.n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, cfg.sample_rate / 2.0, cfg.n_fft // 2 + 1)

    fb = np.zeros((cfg.n_mels, cfg.n_fft // 2 + 1), dtype=np.float32)
    for i in range(cfg.n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fft_freqs - left) / max(center - left, 1.0e-12)
        down = (right - fft_freqs) / max(right - center, 1.0e-12)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    denom = np.maximum(fb.sum(axis=1, keepdims=True), 1.0e-12)
    return fb / denom


def load_wav_1s(path: Path, cfg: FeatureConfig) -> np.ndarray:
    sr, audio = scipy.io.wavfile.read(path)
    if sr != cfg.sample_rate:
        raise ValueError(f"{path}: expected {cfg.sample_rate} Hz, got {sr} Hz")

    if audio.ndim != 1:
        audio = audio[:, 0]
    if audio.dtype == np.int16:
        y = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        y = audio.astype(np.float32) / 2147483648.0
    else:
        y = audio.astype(np.float32)

    if y.size < cfg.clip_samples:
        y = np.pad(y, (0, cfg.clip_samples - y.size))
    elif y.size > cfg.clip_samples:
        y = y[: cfg.clip_samples]
    return y.astype(np.float32, copy=False)


def log_mel_feature(path: Path, cfg: FeatureConfig, mel_fb: np.ndarray) -> np.ndarray:
    y = load_wav_1s(path, cfg)
    starts = np.arange(0, cfg.clip_samples - cfg.window_samples + 1, cfg.hop_samples)
    frames = np.stack([y[s : s + cfg.window_samples] for s in starts]).astype(np.float32)
    frames *= np.hanning(cfg.window_samples).astype(np.float32)[None, :]
    spec = np.fft.rfft(frames, n=cfg.n_fft, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = power @ mel_fb.T
    log_mel = np.log(mel + cfg.log_eps).astype(np.float32)
    return log_mel


def rows_for_split(rows: Sequence[ManifestRow], split: str) -> List[ManifestRow]:
    return [r for r in rows if r.split == split]


def extract_features_for_split(
    dataset_root: Path,
    rows: Sequence[ManifestRow],
    cfg: FeatureConfig,
    max_samples: int | None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    selected = list(rows[: max_samples or len(rows)])
    mel_fb = mel_filterbank(cfg)
    x = np.empty((len(selected), cfg.frame_count, cfg.n_mels), dtype=np.float32)
    y = np.empty((len(selected),), dtype=np.int64)
    paths: List[str] = []
    t0 = time.time()
    for i, row in enumerate(selected):
        x[i] = log_mel_feature(dataset_root / row.relpath, cfg, mel_fb)
        y[i] = row.label_id
        paths.append(row.relpath)
        if (i + 1) % 1000 == 0 or (i + 1) == len(selected):
            rate = (i + 1) / max(time.time() - t0, 1.0e-9)
            print(f"feature_progress,{i + 1},{len(selected)},{rate:.2f}")
    return x, y, paths


def save_split(cache_dir: Path, split: str, x: np.ndarray, y: np.ndarray, paths: Sequence[str]) -> None:
    np.save(cache_dir / f"features_{split}.npy", x.astype(np.float32, copy=False))
    np.save(cache_dir / f"labels_{split}.npy", y.astype(np.int64, copy=False))
    with (cache_dir / f"paths_{split}.txt").open("w", encoding="utf-8") as f:
        for p in paths:
            f.write(f"{p}\n")


def load_manifest(path: Path) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(ManifestRow(r["relpath"], r["label"], int(r["label_id"]), r["split"]))
    return rows


def prepare_features(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = extract_dataset(data_dir)
    cfg = FeatureConfig()

    labels_path = cache_dir / "labels_35.json"
    labels_path.write_text(json.dumps(LABELS_35, indent=2) + "\n", encoding="utf-8")

    manifest_path = cache_dir / "speech_commands_v2_manifest.csv"
    rows = build_manifest(dataset_root, manifest_path, args.limit_per_class)

    split_data = {}
    for split in ["train", "validation", "test"]:
        out_x = cache_dir / f"features_{split}.npy"
        out_y = cache_dir / f"labels_{split}.npy"
        out_p = cache_dir / f"paths_{split}.txt"
        if out_x.exists() and out_y.exists() and out_p.exists() and not args.force:
            print(f"features_skip,{split},{out_x}")
            split_data[split] = np.load(out_x, mmap_mode="r")
            continue
        x, y, paths = extract_features_for_split(
            dataset_root, rows_for_split(rows, split), cfg, args.max_samples_per_split
        )
        split_data[split] = x
        save_split(cache_dir, split, x, y, paths)

    train_x = np.asarray(split_data["train"], dtype=np.float32)
    mean = float(train_x.mean())
    std = float(train_x.std() + 1.0e-6)
    stats = {
        "dataset": "Google Speech Commands V2",
        "task": "35-class keyword spotting",
        "labels": LABELS_35,
        "feature_config": asdict(cfg),
        "feature_shape": [cfg.frame_count, cfg.n_mels],
        "normalization_mean": mean,
        "normalization_std": std,
    }
    (cache_dir / "feature_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    for split in ["train", "validation", "test"]:
        x_path = cache_dir / f"features_{split}.npy"
        x = np.asarray(np.load(x_path), dtype=np.float32)
        x = (x - mean) / std
        np.save(x_path, x.astype(np.float32, copy=False))
        print(f"features_normalized,{split},{x_path},{x.shape}")

    summary = {
        "manifest": str(manifest_path),
        "cache_dir": str(cache_dir),
        "archive_sha256": sha256_file(data_dir / ARCHIVE_NAME) if (data_dir / ARCHIVE_NAME).exists() else None,
        "splits": {
            split: int(np.load(cache_dir / f"labels_{split}.npy", mmap_mode="r").shape[0])
            for split in ["train", "validation", "test"]
        },
        **stats,
    }
    (cache_dir / "workload_a_dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"prepare_done,{cache_dir}")


class FeatureDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str):
        self.x = np.load(cache_dir / f"features_{split}.npy", mmap_mode="r")
        self.y = np.load(cache_dir / f"labels_{split}.npy", mmap_mode="r")

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.array(self.x[idx], dtype=np.float32, copy=True)).unsqueeze(0)
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return x, y


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int] = (1, 1), dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpeechCommandsDSCNN(nn.Module):
    def __init__(self, classes: int = 35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            DepthwiseSeparableBlock(32, 64, stride=(2, 2)),
            DepthwiseSeparableBlock(64, 64),
            DepthwiseSeparableBlock(64, 128, stride=(2, 2)),
            DepthwiseSeparableBlock(128, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += float(loss.item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.numel())
    return total_loss / max(total, 1), correct / max(total, 1)


def make_loader(cache_dir: Path, split: str, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        FeatureDataset(cache_dir, split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def train_model(args: argparse.Namespace) -> None:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cache_dir = Path(args.cache_dir).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else "cuda" if torch.cuda.is_available() else "cpu")
    model = SpeechCommandsDSCNN(classes=len(LABELS_35)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    train_loader = make_loader(cache_dir, "train", args.batch_size, True, args.workers)
    val_loader = make_loader(cache_dir, "validation", args.batch_size, False, args.workers)
    test_loader = make_loader(cache_dir, "test", args.batch_size, False, args.workers)

    log_path = results_dir / "workload_a_training_log.csv"
    best_val = -1.0
    best_path = artifact_dir / "workload_a_dscnn_best.pt"
    t0 = time.time()

    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "elapsed_s"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                optimizer.step()
                train_loss += float(loss.item()) * int(yb.numel())
                correct += int((logits.argmax(dim=1) == yb).sum().item())
                total += int(yb.numel())
            scheduler.step()
            val_loss, val_acc = evaluate(model, val_loader, device)
            train_loss /= max(total, 1)
            train_acc = correct / max(total, 1)
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            w.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr, elapsed])
            f.flush()
            print(
                "train_epoch,"
                f"{epoch},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f},{lr:.8f},{elapsed:.1f}"
            )
            if val_acc > best_val:
                best_val = val_acc
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "labels": LABELS_35,
                        "architecture": "compact DS-CNN keyword spotter",
                        "feature_stats": json.loads((cache_dir / "feature_stats.json").read_text(encoding="utf-8")),
                        "parameters": count_parameters(model),
                        "epoch": epoch,
                        "validation_accuracy": val_acc,
                    },
                    best_path,
                )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, device)
    feature_stats = json.loads((cache_dir / "feature_stats.json").read_text(encoding="utf-8"))
    summary = {
        "dataset": "Google Speech Commands V2",
        "task": "35-class keyword spotting",
        "model": "compact depthwise-separable CNN",
        "labels": LABELS_35,
        "input_feature_shape": feature_stats["feature_shape"],
        "output": "Dense(35) logits; no model Softmax",
        "parameter_count": count_parameters(model),
        "best_validation_accuracy": best_val,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "checkpoint": str(best_path),
        "training_log": str(log_path),
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
    }
    (results_dir / "workload_a_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"train_done,{best_path},{test_acc:.6f}")


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        chunks.append(model(xb).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def softmax_fp(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float64)


def qmul_q16_round(a: int, b: int) -> int:
    return int(((int(a) * int(b)) + (1 << 15)) >> 16)


def wrap_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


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


def exp_pwl_q16(x_q16: int) -> int:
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


def recip_sum_q2_30(sum_q16: int) -> int:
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


def software_softmax_q16_pwl_recip_one(logits_q16: np.ndarray) -> np.ndarray:
    vals = [wrap_i32(int(v)) for v in logits_q16.tolist()]
    max_x = max(vals)
    exps = [exp_pwl_q16(v - max_x) for v in vals]
    sum64 = sum(exps)
    sum_q16 = 1 if sum64 == 0 else (sum64 & 0xFFFFFFFF)
    inv_sum = recip_sum_q2_30(sum_q16)
    return np.asarray([((int(e) * inv_sum) >> 30) & 0xFFFFFFFF for e in exps], dtype=np.int64).astype(np.int32)


def exp_taylor7_q16(x: int) -> int:
    one = 1 << 16
    coeffs = [32768, 10923, 2731, 546, 91, 13]
    x2 = qmul_q16_round(x, x)
    x3 = qmul_q16_round(x2, x)
    x4 = qmul_q16_round(x3, x)
    x5 = qmul_q16_round(x4, x)
    x6 = qmul_q16_round(x5, x)
    x7 = qmul_q16_round(x6, x)
    terms = [one, x, qmul_q16_round(x2, coeffs[0]), qmul_q16_round(x3, coeffs[1])]
    terms += [qmul_q16_round(x4, coeffs[2]), qmul_q16_round(x5, coeffs[3])]
    terms += [qmul_q16_round(x6, coeffs[4]), qmul_q16_round(x7, coeffs[5])]
    y = 0
    for term in terms:
        y = wrap_i32(y + term)
    return 0 if y < 0 else y


def software_softmax_q16_taylor_shift_one(logits_q16: np.ndarray) -> np.ndarray:
    x_min = -(8 << 16)
    vals = [int(v) for v in logits_q16.tolist()]
    max_x = max(vals)
    exps = []
    total = 0
    for v in vals:
        x = v - max_x
        if x < x_min:
            x = x_min
        e = exp_taylor7_q16(x)
        exps.append(e)
        total = wrap_i32(total + e)
    if total <= 0:
        total = 1
    tmp = total
    shift = 0
    while tmp > (1 << 16):
        tmp >>= 1
        shift += 1
    return np.asarray([e >> shift for e in exps], dtype=np.int32)


def quantize_logits_q16(logits: np.ndarray) -> Tuple[np.ndarray, int]:
    scaled = np.rint(logits.astype(np.float64) * Q16)
    clipped = np.clip(scaled, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    saturation_count = int(np.count_nonzero(scaled != clipped))
    return clipped.astype(np.int32), saturation_count


def threshold_curve(max_probs: np.ndarray) -> List[Tuple[float, float]]:
    thresholds = [round(float(x), 2) for x in np.arange(0.5, 0.9001, 0.05)]
    return [(tau, float(np.mean(max_probs >= tau))) for tau in thresholds]


def write_curve_csv(path: Path, curves: Dict[str, List[Tuple[float, float]]]) -> None:
    thresholds = [tau for tau, _ in next(iter(curves.values()))]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tau", *curves.keys()])
        for i, tau in enumerate(thresholds):
            w.writerow([tau, *[curves[name][i][1] for name in curves]])


def plot_curve(path: Path, curves: Dict[str, List[Tuple[float, float]]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=160)
    for name, curve in curves.items():
        xs = [x for x, _ in curve]
        ys = [y for _, y in curve]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=name)
    ax.set_xlabel("Confidence threshold tau")
    ax.set_ylabel("Accepted fraction")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export_logits_and_curves(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    plot_dir = Path(args.plot_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else "cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = artifact_dir / "workload_a_dscnn_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = SpeechCommandsDSCNN(classes=len(LABELS_35)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(cache_dir, "test", args.batch_size, False, args.workers)
    logits = collect_logits(model, loader, device)
    labels = np.load(cache_dir / "labels_test.npy")
    paths = (cache_dir / "paths_test.txt").read_text(encoding="utf-8").splitlines()

    probs_fp = softmax_fp(logits)
    fp_max = probs_fp.max(axis=1)
    q16_logits, saturation_count = quantize_logits_q16(logits)
    software_probs_q16 = np.stack([software_softmax_q16_taylor_shift_one(row) for row in q16_logits])
    software_max = software_probs_q16.max(axis=1).astype(np.float64) / Q16

    np.save(artifact_dir / "workload_a_test_logits.npy", logits.astype(np.float32))
    np.save(artifact_dir / "workload_a_test_labels.npy", labels.astype(np.int64))
    np.save(artifact_dir / "workload_a_test_logits_q16.npy", q16_logits.astype(np.int32))
    np.save(artifact_dir / "workload_a_test_software_probs_q16.npy", software_probs_q16.astype(np.int32))

    logits_csv = results_dir / "workload_a_test_logits.csv"
    with logits_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "relpath", "label", "label_id", *[f"logit_{label}" for label in LABELS_35]])
        for i, row in enumerate(logits):
            w.writerow([i, paths[i], LABELS_35[int(labels[i])], int(labels[i]), *[f"{v:.8g}" for v in row]])

    curves = {
        "fp_reference": threshold_curve(fp_max),
        "rv32im_software_emulation": threshold_curve(software_max),
    }
    write_curve_csv(results_dir / "workload_a_initial_threshold_curves.csv", curves)
    plot_curve(plot_dir / "workload_a_initial_threshold_curves.png", curves)

    tau_07 = {
        name: next(frac for tau, frac in curve if abs(tau - 0.7) < 1.0e-9)
        for name, curve in curves.items()
    }
    correct = logits.argmax(axis=1) == labels
    summary = {
        "dataset": "Google Speech Commands V2",
        "classifier": "compact depthwise-separable CNN keyword spotter",
        "classes": len(LABELS_35),
        "test_samples": int(labels.shape[0]),
        "test_accuracy_from_logits": float(np.mean(correct)),
        "logit_shape": list(logits.shape),
        "q16_logit_min": int(q16_logits.min()),
        "q16_logit_max": int(q16_logits.max()),
        "q16_saturation_count": saturation_count,
        "tau_0_7": tau_07,
        "outputs": {
            "logits_npy": str(artifact_dir / "workload_a_test_logits.npy"),
            "labels_npy": str(artifact_dir / "workload_a_test_labels.npy"),
            "logits_q16_npy": str(artifact_dir / "workload_a_test_logits_q16.npy"),
            "logits_csv": str(logits_csv),
            "initial_threshold_curves_csv": str(results_dir / "workload_a_initial_threshold_curves.csv"),
            "initial_threshold_curves_plot": str(plot_dir / "workload_a_initial_threshold_curves.png"),
        },
        "note": "The coprocessor curve is intentionally not filled here; this setup exports Q16.16 logits for the board run.",
    }
    (results_dir / "workload_a_export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"export_done,{results_dir / 'workload_a_export_summary.json'}")


def cmd_status(args: argparse.Namespace) -> None:
    root = classifier_root_from_script()
    paths = {
        "archive": Path(args.data_dir) / ARCHIVE_NAME,
        "dataset_root": Path(args.data_dir) / DATASET_DIRNAME,
        "cache": Path(args.cache_dir),
        "checkpoint": Path(args.artifact_dir) / "workload_a_dscnn_best.pt",
        "export_summary": Path(args.results_dir) / "workload_a_export_summary.json",
    }
    print(f"classifier_root,{root}")
    for name, path in paths.items():
        p = path.resolve()
        print(f"{name},{p},{p.exists()}")


def add_common_args(parser: argparse.ArgumentParser, root: Path) -> None:
    parser.add_argument("--data-dir", default=str(root / "data"), help="Dataset archive/extract directory.")
    parser.add_argument("--cache-dir", default=str(root / "cache"), help="Feature cache directory.")
    parser.add_argument("--artifact-dir", default=str(root / "artifacts"), help="Model/logit artifact directory.")
    parser.add_argument("--results-dir", default=str(root / "results"), help="CSV/JSON result directory.")
    parser.add_argument("--plot-dir", default=str(root / "plots"), help="Plot output directory.")


def main() -> None:
    root = classifier_root_from_script()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download")
    add_common_args(p, root)
    p.set_defaults(func=lambda args: download_dataset(Path(args.data_dir).resolve()))

    p = sub.add_parser("prepare")
    add_common_args(p, root)
    p.add_argument("--force", action="store_true", help="Rebuild feature arrays even if they exist.")
    p.add_argument("--limit-per-class", type=int, default=None, help="Optional smoke-test cap per class.")
    p.add_argument("--max-samples-per-split", type=int, default=None, help="Optional smoke-test cap per split.")
    p.set_defaults(func=prepare_features)

    p = sub.add_parser("train")
    add_common_args(p, root)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--seed", type=int, default=20260518)
    p.add_argument("--device", default=None)
    p.set_defaults(func=train_model)

    p = sub.add_parser("export")
    add_common_args(p, root)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.set_defaults(func=export_logits_and_curves)

    p = sub.add_parser("status")
    add_common_args(p, root)
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
