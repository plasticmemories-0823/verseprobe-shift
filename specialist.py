"""A third, text-local reader for the human-versus-refined boundary.

This module holds the actual crop, head, training loss and decision functions.
It has no interface for test-set fitting or per-language rules.
"""
from __future__ import annotations

import math
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reader.encoder import amp, load
from reader.windows import Input, padded, view

SEED = 1009
WIDTH = 320
EPOCHS = 3
GROUPS = 6
FREEZE = 2
PEAK = 2.2e-5
OFFSETS = (0.08, 0.50, 0.92)
TERMS = {
    "width": WIDTH, "epochs": EPOCHS, "seed": SEED, "groups": GROUPS, "lr": PEAK,
    "frozen": FREEZE, "paired_gain": 0.22, "smoothing": 0.02, "pair_target": 0.99,
    "short_probability": 0.2, "short_budgets": [160, 224], "offsets": list(OFFSETS),
    "vocabulary": "native tokenizer after NFKC and light typography normalization",
}
_REPLACE = str.maketrans({
    **dict.fromkeys("«»“”„‟❝❞〝〞〟", '"'),
    **dict.fromkeys("‘’‚‛‹›❛❜", "'"),
    **dict.fromkeys("‐‑‒–—―−", "-"),
    **dict.fromkeys("\u200b\u2060\ufeff\u00ad", None),
})


def normalize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("One nonempty passage required")
    clean = unicodedata.normalize("NFKC", text).translate(_REPLACE)
    # Keep joining controls that can matter for Arabic orthography.
    return " ".join(clean.split()) or text


def new_model(base, *, checkpoint=None):
    model = load(base, frozen=FREEZE)
    last = nn.Linear(model.classifier[-1].in_features, 2)
    nn.init.normal_(last.weight, std=0.018)
    nn.init.zeros_(last.bias)
    model.classifier[-1] = last
    if checkpoint is not None:
        model.restore(checkpoint)
    return model


def views(tokens):
    return [view(tokens, WIDTH, "span", pos) for pos in OFFSETS]


def training_views(cache, indices, rng):
    rows = []
    for group in indices:
        width = rng.choice(TERMS["short_budgets"]) if rng.random() < TERMS["short_probability"] else WIDTH
        pos = rng.random()
        for label in (0, 2):
            rows.append(view(cache.read(3 * group + label), width, "span", pos))
    return padded(rows)


def objective(logits):
    if logits.ndim != 2 or logits.shape[1] != 2 or not len(logits) or len(logits) % 2:
        raise ValueError("Ordered human and refined document pairs required")
    target = torch.arange(2, device=logits.device).repeat(len(logits) // 2)
    single = F.cross_entropy(logits, target, label_smoothing=TERMS["smoothing"])
    margin = (logits[:, 1] - logits[:, 0]).reshape(-1, 2)
    contrast = 0.5 * (margin[:, 1] - margin[:, 0])
    pair = F.binary_cross_entropy_with_logits(contrast, torch.full_like(contrast, TERMS["pair_target"]))
    gain = TERMS["paired_gain"]
    return (1.0 - gain) * single + gain * pair


@torch.inference_mode()
def infer_tokens(net, tokens, device):
    batch = torch.as_tensor(padded(views(tokens)), device=device)
    with amp(device):
        z = net(batch)
    return float(np.mean(np.diff(z.cpu().numpy().astype(float), axis=-1)))


def adjust(logits, margin, coef):
    # The original generated-class routing stays frozen.
    x = np.asarray(logits, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all() or not math.isfinite(margin):
        raise ValueError("One passage's finite scores required")
    scales = np.asarray(coef, dtype=float)
    if scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales[:2] < 0) or np.any(scales[:2] > 4):
        raise ValueError("Invalid fitted adjustment")
    if int(x.argmax()) == 1:
        return 1
    score = float(scales @ np.array([x[2]-x[0], margin, 1.0]))
    return 2 if score > 0 else 0


class Specialist:
    def __init__(self, base, checkpoint, device):
        self.device = torch.device(device)
        self.tokenizer = Input(base)
        self.net = new_model(base, checkpoint=checkpoint).to(self.device).eval()

    def margin(self, text):
        return infer_tokens(self.net, self.tokenizer(normalize(text)), self.device)
