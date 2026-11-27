"""Fine-tune Whisper small on Bangla speech (OpenSLR 53), with unseen test speakers."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
import torch
from torch.utils.data import DataLoader, Dataset

from omnibarta.language import clean_text

MAX_LABELS = 200


@dataclass(frozen=True)
class Clip:
    path: Path
    speaker: str
    text: str


def read_openslr(folder: Path) -> list[Clip]:
    """Rows of ``utt_spk_text.tsv`` (file id, speaker id, transcript) whose audio file exists."""
    table = next(folder.rglob("utt_spk_text.tsv"))
    files = {p.stem: p for p in folder.rglob("*.flac")}
    with table.open(encoding="utf-8") as handle:
        rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [Clip(files[r[0]], r[1], clean_text(r[2])) for r in rows if r[0] in files and clean_text(r[2])]


def split_by_speaker(clips: list[Clip], validation: int, seed: int = 42) -> tuple[list[Clip], list[Clip]]:
    """Whole speakers move to validation until it holds about ``validation`` clips."""
    speakers = sorted({c.speaker for c in clips})
    random.Random(seed).shuffle(speakers)
    count = {s: 0 for s in speakers}
    for clip in clips:
        count[clip.speaker] += 1
    held, total = set(), 0
    for speaker in speakers:
        if total >= validation:
            break
        if count[speaker] <= 2 * validation:  # a very large speaker stays in training
            held.add(speaker)
            total += count[speaker]
    return [c for c in clips if c.speaker not in held], [c for c in clips if c.speaker in held]


def load_audio(path: Path, rate: int = 16000) -> np.ndarray:
    wave, found = soundfile.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if found != rate:
        from scipy.signal import resample_poly

        wave = resample_poly(wave, rate, found).astype(np.float32)
    return wave


class SpeechSet(Dataset):
    def __init__(self, clips: list[Clip], processor) -> None:
        self.clips, self.processor = clips, processor

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict:
        clip = self.clips[index]
        features = self.processor.feature_extractor(load_audio(clip.path), sampling_rate=16000).input_features[0]
        labels = self.processor.tokenizer(clip.text, truncation=True, max_length=MAX_LABELS).input_ids
        return {"features": np.asarray(features, dtype=np.float32), "labels": labels}


@dataclass
class Collate:
    start_token: int

    def __call__(self, rows: list[dict]) -> dict:
        """``input_features [B, 80, 3000]``, ``labels [B, T]`` with -100 padding."""
        features = torch.from_numpy(np.stack([r["features"] for r in rows]))
        # The model adds the start token itself when it shifts the labels right.
        labels = [r["labels"][1:] if r["labels"][0] == self.start_token else r["labels"] for r in rows]
        longest = max(map(len, labels))
        padded = torch.tensor([row + [-100] * (longest - len(row)) for row in labels])
        assert features.shape[1:] == (80, 3000), features.shape
        return {"input_features": features, "labels": padded}


@torch.inference_mode()
def transcribe(model, processor, waves: list[np.ndarray], batch: int = 16) -> list[str]:
    model.eval()
    device, kind = model.device, model.dtype
    texts: list[str] = []
    for start in range(0, len(waves), batch):
        features = processor.feature_extractor(waves[start : start + batch], sampling_rate=16000,
                                               return_tensors="pt").input_features  # fmt: skip
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ids = model.generate(features.to(device, kind), language="bengali", task="transcribe", max_new_tokens=MAX_LABELS)
        texts += processor.batch_decode(ids, skip_special_tokens=True)
    return [clean_text(t) for t in texts]


def train(model, processor, train_clips: list[Clip], val_clips: list[Clip], output: Path, steps: int,
          batch: int = 16, lr: float = 1e-5, every: int = 500, workers: int = 4, log=print) -> list[dict]:  # fmt: skip
    """Train ``steps`` batches and keep the model with the lowest validation word error rate."""
    from omnibarta.metrics import error_rates

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.config.use_cache = False
    model.config.apply_spec_augment = True
    model.config.mask_time_prob, model.config.mask_time_length = 0.05, 10
    model.config.mask_feature_prob, model.config.mask_feature_length = 0.05, 8
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = DataLoader(SpeechSet(train_clips, processor), batch_size=batch, shuffle=True, num_workers=workers,
                        collate_fn=Collate(model.config.decoder_start_token_id), drop_last=True,
                        persistent_workers=workers > 0)  # fmt: skip
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    val_waves = [load_audio(c.path) for c in val_clips]
    history, best, done, running = [], float("inf"), 0, 0.0
    while done < steps:
        for data in loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**{k: v.to(device) for k, v in data.items()}).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("training loss is not finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            done += 1
            running += loss.item()
            if done % every == 0 or done == steps:
                model.config.use_cache = True
                rates = error_rates(transcribe(model, processor, val_waves), [c.text for c in val_clips], "bn")
                model.config.use_cache = False
                history.append({"step": done, "train_loss": round(running / (done - (history[-1]["step"] if history else 0)), 4),
                                "validation": rates})  # fmt: skip
                running = 0.0
                log(history[-1])
                if rates["wer"] < best:
                    best = rates["wer"]
                    model.config.use_cache = True
                    model.save_pretrained(output)
                    processor.save_pretrained(output)
                    model.config.use_cache = False
            if done >= steps:
                break
    return history
