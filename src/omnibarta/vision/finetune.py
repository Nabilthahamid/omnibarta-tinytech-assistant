"""Train the projection head with supervised contrastive loss, evaluate and set thresholds.

Photos of the same product are positives. One real photo of every product that has three or
more is held out completely: it is never trained on, and is used as the honest test query.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from omnibarta.vision.search import ProjectionHead
from omnibarta.vision.search import ImageIndex, Thresholds


def phone_like(image: Image.Image, rng: random.Random) -> np.ndarray:
    """Imitate a customer's photo: other background, angle, crop, light and blur."""
    torch.manual_seed(rng.randrange(2**31))
    scale = rng.uniform(0.55, 1.0)
    size = 384
    canvas = Image.new("RGB", (size, size), tuple(rng.randrange(256) for _ in range(3)))
    small = image.copy()
    small.thumbnail((int(size * scale), int(size * scale)))
    canvas.paste(small, (rng.randrange(size - small.width + 1), rng.randrange(size - small.height + 1)))
    pipeline = T.Compose([
        T.RandomPerspective(0.3, p=0.6, fill=rng.randrange(256)),
        T.RandomRotation(20, fill=rng.randrange(256)),
        T.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        T.ColorJitter(0.35, 0.35, 0.3, 0.03),
        T.RandomApply([T.GaussianBlur(5, (0.3, 2.0))], p=0.4),
    ])  # fmt: skip
    return np.asarray(pipeline(canvas), dtype=np.uint8).copy()


def supcon_loss(vectors: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Supervised contrastive loss on L2-normalised vectors ``[B, D]``."""
    similarity = vectors @ vectors.T / temperature
    self_mask = torch.eye(len(vectors), dtype=torch.bool, device=vectors.device)
    similarity = similarity.masked_fill(self_mask, float("-inf"))
    positive = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    counts = positive.sum(1)
    keep = counts > 0
    assert keep.any(), "every batch needs at least one pair of the same product"
    return -(torch.where(positive, log_prob, 0.0).sum(1)[keep] / counts[keep]).mean()


@dataclass
class Photos:
    """Features of the catalog photos and of their augmented views."""

    originals: torch.Tensor  # [N, D]
    views: torch.Tensor  # [N, V, D]
    product_ids: np.ndarray  # [N]
    held_out: np.ndarray  # [N] bool: real photos never used for training


def choose_held_out(product_ids: list[int], seed: int = 42, minimum: int = 3) -> np.ndarray:
    rng = random.Random(seed)
    rows: dict[int, list[int]] = {}
    for index, product in enumerate(product_ids):
        rows.setdefault(product, []).append(index)
    held = np.zeros(len(product_ids), bool)
    for members in rows.values():
        if len(members) >= minimum:
            held[rng.choice(members)] = True
    return held


def train_head(photos: Photos, steps: int = 600, products_per_batch: int = 64, views_per_product: int = 4,
               lr: float = 3e-4, seed: int = 42, device: str = "cpu", on_step=None) -> ProjectionHead:  # fmt: skip
    """Batches of P products x K views drawn from non-held-out photos."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pool: dict[int, list[torch.Tensor]] = {}
    for row, product in enumerate(photos.product_ids):
        if not photos.held_out[row]:
            pool.setdefault(int(product), []).extend([photos.originals[row], *photos.views[row]])
    stacked = {p: torch.stack(v) for p, v in pool.items()}
    head = ProjectionHead(photos.originals.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    names = list(stacked)
    for step in range(1, steps + 1):
        chosen = rng.sample(names, min(products_per_batch, len(names)))
        batch = torch.cat([stacked[p][[rng.randrange(len(stacked[p])) for _ in range(views_per_product)]] for p in chosen])
        labels = torch.arange(len(chosen)).repeat_interleave(views_per_product)
        loss = supcon_loss(head(batch.to(device)), labels.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if on_step and (step % 25 == 0 or step == steps):
            on_step(step, loss.item())
    return head.cpu().eval()


@torch.inference_mode()
def evaluate(photos: Photos, query_views: torch.Tensor, head: ProjectionHead | None) -> dict:
    """Two tests against a gallery of the non-held-out real photos.

    ``held_out``: a different real photo of the product. ``augmented``: ``query_views [N, D]``,
    new phone-like versions of gallery photos. ``unknown`` queries have their product removed.
    """
    project = (lambda x: head(x)) if head is not None else (lambda x: x)
    gallery_rows = np.flatnonzero(~photos.held_out)
    index = ImageIndex(project(photos.originals[gallery_rows]), photos.product_ids[gallery_rows].tolist())
    result, scores = {}, {}
    for name, rows, features in (
        ("held_out", np.flatnonzero(photos.held_out), photos.originals),
        ("augmented", gallery_rows, query_views),
    ):
        queries = project(features[rows])
        hit1 = hit5 = 0
        known, unknown = [], []
        for query, row in zip(queries, rows):
            truth = int(photos.product_ids[row])
            ranked = index.rank(query)
            hit1 += ranked[0][0] == truth
            hit5 += truth in [p for p, _ in ranked]
            known.append((ranked[0][1], ranked[0][1] - ranked[1][1], ranked[0][0] == truth))
            without = index.rank(query, exclude_rows=np.flatnonzero(index.product_ids == truth))
            unknown.append((without[0][1], without[0][1] - without[1][1]))
        result[name] = {"queries": len(rows), "recall_at_1": round(hit1 / len(rows), 4),
                        "recall_at_5": round(hit5 / len(rows), 4)}  # fmt: skip
        scores[name] = (known, unknown)
    return {"metrics": result, "scores": scores, "gallery_photos": len(gallery_rows)}


def calibrate(scores: dict, max_false_accept: float = 0.05) -> tuple[Thresholds, dict]:
    """Pick the thresholds on real held-out and augmented queries.

    ``floor``: below it almost no correct match is found. The match rule is the loosest one
    that confidently accepts at most ``max_false_accept`` of the unknown-product queries.
    """
    known = [k for pair in scores.values() for k in pair[0]]
    unknown = [u for pair in scores.values() for u in pair[1]]
    correct = np.array([s for s, _, ok in known if ok])
    floor = float(np.percentile(correct, 2))
    best, best_rate = None, -1.0
    for match in np.quantile(correct, np.linspace(0.02, 0.9, 45)):
        for margin in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
            false_accept = np.mean([s >= match and m >= margin for s, m in unknown])
            accepted = [ok for s, m, ok in known if s >= match and m >= margin]
            if false_accept <= max_false_accept and accepted and np.mean(accepted) >= 0.9:
                rate = len(accepted) / len(known)
                if rate > best_rate:
                    best, best_rate = Thresholds(float(match), float(margin), floor), rate
    if best is None:  # nothing is safe enough: always show choices instead of claiming a match
        best = Thresholds(match_score=1.01, margin=1.0, floor=floor)
    accepted = [ok for s, m, ok in known if s >= best.match_score and m >= best.margin]
    summary = {
        "confident_answers": round(len(accepted) / len(known), 4),
        "confident_answers_correct": round(float(np.mean(accepted)), 4) if accepted else None,
        "unknown_products_wrongly_confident": round(float(np.mean(
            [s >= best.match_score and m >= best.margin for s, m in unknown])), 4),  # fmt: skip
        "unknown_products_rejected_outright": round(float(np.mean([s < best.floor for s, _ in unknown])), 4),
    }
    return best, summary
