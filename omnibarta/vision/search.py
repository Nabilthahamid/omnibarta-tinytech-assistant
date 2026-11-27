"""Product photo search: frozen SigLIP 2 features, a small trained head and a similarity index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

ENCODER = "google/siglip2-base-patch16-224"


class ImageEncoder:
    """RGB arrays to L2-normalised pooled features ``[N, D]`` from the frozen encoder."""

    def __init__(self, name: str = ENCODER, cache_dir=None, device: str | None = None) -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(name, cache_dir=cache_dir, local_files_only=True, use_fast=False)
        model = AutoModel.from_pretrained(name, cache_dir=cache_dir, local_files_only=True)
        self.model = model.vision_model.to(self.device, self.dtype).eval().requires_grad_(False)
        self.width = self.model.config.hidden_size

    @torch.inference_mode()
    def __call__(self, images: list[np.ndarray], batch: int = 32) -> torch.Tensor:
        out = []
        for start in range(0, len(images), batch):
            pixels = self.processor(images=images[start : start + batch], return_tensors="pt",
                                    input_data_format="channels_last")["pixel_values"]  # fmt: skip
            assert pixels.shape[1] == 3, pixels.shape
            pooled = self.model(pixel_values=pixels.to(self.device, self.dtype)).pooler_output
            out.append(nn.functional.normalize(pooled.float(), dim=-1).cpu())
        return torch.cat(out).clone()


class ProjectionHead(nn.Module):
    """Residual projection: it starts equal to the frozen features and learns a correction."""

    def __init__(self, width: int, hidden: int = 512) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(features + self.body(features), dim=-1)


@dataclass
class ImageResult:
    decision: str  # "match" | "ambiguous" | "not_found"
    candidates: list[tuple[int, float]]  # (product_id, similarity), best first


@dataclass
class Thresholds:
    match_score: float = 0.9  # at least this similar ...
    margin: float = 0.03  # ... and this far ahead of the next product: confident match
    floor: float = 0.7  # below this: not in the catalog


class ImageIndex:
    """One vector per catalog photo; a product scores as its best photo."""

    def __init__(self, vectors: torch.Tensor, product_ids: list[int], thresholds: Thresholds | None = None) -> None:
        assert vectors.ndim == 2 and len(vectors) == len(product_ids), (vectors.shape, len(product_ids))
        self.vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
        self.product_ids = np.asarray(product_ids)
        self.thresholds = thresholds or Thresholds()

    def rank(self, query: torch.Tensor, top: int = 5, exclude_rows: np.ndarray | None = None) -> list[tuple[int, float]]:
        scores = (self.vectors @ query.float()).numpy().copy()
        if exclude_rows is not None:
            scores[exclude_rows] = -np.inf
        best: dict[int, float] = {}
        for row in np.argsort(-scores):
            if not np.isfinite(scores[row]):
                break
            best.setdefault(int(self.product_ids[row]), float(scores[row]))
            if len(best) == top:
                break
        return list(best.items())

    def decide(self, ranked: list[tuple[int, float]]) -> ImageResult:
        t = self.thresholds
        if not ranked or ranked[0][1] < t.floor:
            return ImageResult("not_found", ranked[:3])
        lead = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else -1.0)
        if ranked[0][1] >= t.match_score and lead >= t.margin:
            return ImageResult("match", ranked[:1])
        return ImageResult("ambiguous", ranked[:3])

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        torch.save({"vectors": self.vectors.half(), "product_ids": self.product_ids.tolist(),
                    "thresholds": vars(self.thresholds), **(extra or {})}, path)  # fmt: skip


class ImageSearch:
    """Encoder, optional trained head and the catalog index."""

    def __init__(self, folder: str | Path, encoder) -> None:
        from omnibarta.vision.search import ProjectionHead

        folder = Path(folder)
        if not (folder / "index.pt").is_file():
            raise FileNotFoundError(f"no image index in {folder}; run scripts/train/photo_search.py")
        data = torch.load(folder / "index.pt", map_location="cpu", weights_only=True)
        self.encoder = encoder
        self.head = None
        if data["use_head"]:
            self.head = ProjectionHead(encoder.width)
            self.head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu", weights_only=True))
            self.head.eval()
        self.index = ImageIndex(data["vectors"].float(), data["product_ids"], Thresholds(**data["thresholds"]))

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> ImageResult:
        """``image`` is uint8 RGB ``[H, W, 3]``."""
        features = self.encoder([image])
        if self.head is not None:
            features = self.head(features)
        return self.index.decide(self.index.rank(features[0]))
