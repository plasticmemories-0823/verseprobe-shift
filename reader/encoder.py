"""Shared encoder. The triplet term exists only in the training objective."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .windows import REVISION, asset


class Author(nn.Module):
    def __init__(self, backbone, frozen=2):
        super().__init__()
        if not 0 <= frozen <= len(backbone.encoder.layer):
            raise ValueError("Invalid number of frozen layers")
        self.backbone = backbone
        self.frozen = frozen
        backbone.embeddings.requires_grad_(False)
        for layer in backbone.encoder.layer[:frozen]:
            layer.requires_grad_(False)
        z = backbone.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * z),
            nn.Dropout(0.13),
            nn.Linear(2 * z, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 3),
        )
        for part in self.classifier:
            if isinstance(part, nn.Linear):
                nn.init.normal_(part.weight, std=0.018)
                nn.init.zeros_(part.bias)

    def forward(self, ids):
        keep = ids.ne(1)
        hidden = self.backbone(
            input_ids=ids, attention_mask=keep, return_dict=True
        ).last_hidden_state
        tokens = keep & ids.ne(0) & ids.ne(2)
        total = (hidden.float() * tokens[..., None]).sum(1)
        pooled = total / tokens.sum(1, keepdim=True).clamp_min(1)
        return self.classifier(torch.cat([hidden[:, 0].float(), pooled], dim=1)).float()

    def trainable(self):
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    def snapshot(self, path):
        # Avoid redistributing 192M frozen embedding weights.
        save_file(
            {k: p.detach().cpu().contiguous() for k, p in self.trainable().items()},
            str(path),
            metadata={"revision": REVISION, "frozen": str(self.frozen)},
        )

    def restore(self, path):
        values = load_file(str(path), device="cpu")
        expected = self.trainable()
        if set(expected) != set(values) or any(
            values[k].shape != p.shape or values[k].dtype != p.dtype
            for k, p in expected.items()
        ):
            raise ValueError("Incompatible reader weights")
        with torch.no_grad():
            for k, p in expected.items():
                p.copy_(values[k])
        return self


def load(model, *, frozen=2, trained=None):
    from transformers import XLMRobertaModel

    asset(model, "config.json")
    asset(model, "model.safetensors")
    trunk, report = XLMRobertaModel.from_pretrained(
        model,
        add_pooling_layer=False,
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
        dtype=torch.float32,
    )
    if (
        report.get("missing_keys")
        or report.get("mismatched_keys")
        or report.get("error_msgs")
    ):
        raise ValueError("Uninitialized encoder parameters")
    if len(trunk.encoder.layer) != 12 or trunk.config.vocab_size != 250002:
        raise ValueError("Unexpected encoder")
    net = Author(trunk, frozen)
    if trained is not None:
        net.restore(trained)
    return net


def objective(logits, relative=0.24, smoothing=0.02):
    """Row CE predicts labels. Column CE ranks the same topic's three renderings.

    Input order within each group is human, generated, refined. At inference
    the encoder accepts one document's views and never needs another document.
    """
    if logits.ndim != 2 or logits.shape[1] != 3 or len(logits) % 3 or not len(logits):
        raise ValueError("Ordered triples required")
    if not 0 <= relative <= 1 or not 0 <= smoothing <= 0.2:
        raise ValueError("Invalid loss setting")
    target = torch.arange(3, device=logits.device).repeat(len(logits) // 3)
    absolute = F.cross_entropy(logits, target, label_smoothing=smoothing)
    # Remove each passage's free common offset from the ranking objective.
    normalized = logits - logits.mean(-1, keepdim=True)
    per_class = normalized.reshape(-1, 3, 3).transpose(1, 2).reshape(-1, 3)
    paired = F.cross_entropy(per_class, target, label_smoothing=smoothing)
    return absolute * (1.0 - relative) + relative * paired


def amp(where):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if where.type == "cuda"
        else nullcontext()
    )
