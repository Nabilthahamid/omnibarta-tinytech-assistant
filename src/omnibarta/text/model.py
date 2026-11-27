"""The understanding model: intent and detail (slot) tags on a multilingual transformer encoder.

``JointNLU`` is the network, ``NLU`` loads the trained one and reads a message, and ``BiLSTMEncoder``
is a small encoder with the same interface, used only to compare models fairly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from omnibarta.text.examples import SLOT_TYPES

TAGS = ["O"] + [f"{prefix}-{kind}" for kind in SLOT_TYPES for prefix in ("B", "I")]
IGNORE = -100


class JointNLU(nn.Module):
    """Intent from the first token; one BIO tag per token."""

    def __init__(self, encoder: nn.Module, intents: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(width, intents)
        self.tag_head = nn.Linear(width, len(TAGS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                intent: torch.Tensor | None = None, tags: torch.Tensor | None = None) -> dict:  # fmt: skip
        """``input_ids [B, T]`` -> ``intent_logits [B, intents]``, ``tag_logits [B, T, tags]``."""
        hidden = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        out = {"intent_logits": self.intent_head(hidden[:, 0]), "tag_logits": self.tag_head(hidden)}
        if intent is not None:
            loss = nn.functional.cross_entropy(out["intent_logits"].float(), intent)
            if tags is not None and (tags != IGNORE).any():
                loss = loss + nn.functional.cross_entropy(
                    out["tag_logits"].float().flatten(0, 1), tags.flatten(), ignore_index=IGNORE
                )
            out["loss"] = loss
        return out


def align_tags(offsets: list[tuple[int, int]], spans: list[tuple[int, int, str]] | None) -> list[int]:
    """BIO tag ids per token from character spans.

    Special tokens, and every token of an unlabelled sentence, are ignored by the loss.
    """
    if spans is None:
        return [IGNORE] * len(offsets)
    tags, inside = [], None
    for start, end in offsets:
        if start == end:
            tags.append(IGNORE)
            continue
        found = next((s for s in spans if start < s[1] and end > s[0]), None)
        if found is None:
            tags.append(0)
            inside = None
        else:
            tags.append(TAGS.index(f"{'I' if inside == found else 'B'}-{found[2]}"))
            inside = found
    return tags


def decode_spans(text: str, offsets: list[tuple[int, int]], tag_ids: list[int]) -> list[tuple[str, str]]:
    """``(slot type, text)`` pairs from predicted BIO tags."""
    spans: list[list] = []
    current = None
    for (start, end), tag in zip(offsets, tag_ids):
        name = TAGS[tag]
        if start == end or name == "O":
            current = None
            continue
        prefix, kind = name.split("-", 1)
        if prefix == "I" and current and current[2] == kind:
            current[1] = end
        else:
            current = [start, end, kind]
            spans.append(current)
    return [(kind, text[a:b].strip()) for a, b, kind in spans if text[a:b].strip()]


class BiLSTMEncoder(nn.Module):
    """``input_ids [B, T]`` -> ``last_hidden_state [B, T, 2H]``.

    Position 0 holds the mean over the sentence, because the joint model reads the intent there.
    """

    def __init__(self, vocabulary: int, embedding: int = 128, hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2 * hidden)
        self.embedding = nn.Embedding(vocabulary, embedding)
        self.lstm = nn.LSTM(embedding, hidden, layers, batch_first=True, bidirectional=True, dropout=0.2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        lengths = attention_mask.sum(1).cpu()
        packed = pack_padded_sequence(self.embedding(input_ids), lengths, batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=input_ids.shape[1])
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        mean = (out * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        return SimpleNamespace(last_hidden_state=torch.cat([mean, out[:, 1:]], dim=1))


@dataclass
class Understanding:
    intent: str
    confidence: float
    slots: list[tuple[str, str]] = field(default_factory=list)

    def slot(self, kind: str) -> str | None:
        return next((value for k, value in self.slots if k == kind), None)


class NLU:
    def __init__(self, folder: str | Path, encoder_name: str = "xlm-roberta-base", cache_dir=None,
                 device: str | None = None) -> None:  # fmt: skip
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        folder = Path(folder)
        if not (folder / "model.pt").is_file():
            raise FileNotFoundError(f"no trained model in {folder}; run scripts/train/text_model.py")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.labels, self.temperature = meta["labels"], meta["temperature"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name, cache_dir=cache_dir, local_files_only=True)
        config = AutoConfig.from_pretrained(encoder_name, cache_dir=cache_dir, local_files_only=True)
        self.model = JointNLU(AutoModel.from_config(config, add_pooling_layer=False), len(self.labels))
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.model.to(self.device).eval()

    def __call__(self, text: str) -> Understanding:
        from omnibarta.text.train import predict  # train.py imports this module

        logits, spans = predict(self.model, self.tokenizer, [text], self.device)
        probabilities = torch.softmax(logits[0] / self.temperature, dim=-1)
        best = int(probabilities.argmax())
        return Understanding(self.labels[best], float(probabilities[best]), spans[0])
