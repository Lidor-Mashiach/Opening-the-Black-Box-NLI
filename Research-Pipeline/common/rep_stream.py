"""Streaming forward passes: ONE pass per batch yields predictions AND the
pooled per-layer representations.

WHY
    Step-2 used to run every (premise, paraphrase) pair through the model
    TWICE - once for predict() and once for extract_layer_representations().
    The classification logits and the hidden states come out of the very
    same forward, so streaming both from one pass halves the model time of
    the heaviest inference stage. Step-1c (the bank) uses the same iterator
    and simply ignores the logits.

    The second reason is memory: the old extractors CONCATENATED everything
    into one [n, L, dim] array before saving - fine for a capped bank,
    impossible for the full research scale. This iterator yields one batch
    at a time so the caller can stream into an on-disk memmap or a bounded
    superbatch buffer and never hold the whole tensor.

MIXED PRECISION
    Inference-only forwards run under autocast in the model's configured
    amp dtype (training.amp): bf16 for BERT / RoBERTa / BART, and fp32 for
    DeBERTa - whose attention masking overflows under autocast, the exact
    reason its config pins fp32. This is a pure throughput gain (~1.5-2x on
    the large models) with no effect on predictions or stored fp16 reps.

Pooling mirrors model_utils.extract_layer_representations exactly:
'cls' = first token per layer, 'eos' = last non-padding token per layer
(BART - decoder hidden states), embedding layer dropped.
"""
from contextlib import nullcontext

import numpy as np
import torch

from .model_utils import (_batches, _encode_batch, _layer_hidden_states,
                          prediction_remap)


def _amp_context(cfg, device):
    """Autocast context for inference-only forwards, per the model's config."""
    if device.type != "cuda":
        return nullcontext()
    amp = (cfg.get("training", {}) or {}).get("amp", "bf16")
    if amp == "fp32":
        return nullcontext()                       # DeBERTa: full precision only
    dtype = (torch.bfloat16
             if amp == "bf16" and torch.cuda.is_bf16_supported()
             else torch.float16)
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def iter_predictions_and_reps(model, tokenizer, device, premises, targets,
                              cfg, desc="stream"):
    """Yield (start, end, preds[int64], pooled[float16 b x L x dim]) per batch.

    Predictions are already remapped to the dataset label convention (same
    remap rule as model_utils.predict). Representations are pooled per the
    model's pooling config and cast to float16 - the pipeline's storage
    dtype - before leaving the GPU.
    """
    pooling = cfg["pooling"]
    bs = cfg["encoding"]["batch_size"]
    remap = prediction_remap(model)
    if remap is not None:
        print(f"  [{desc}] remapping checkpoint labels -> dataset convention")
    n = len(premises)
    amp = _amp_context(cfg, device)
    for start, end in _batches(n, bs):
        enc = _encode_batch(tokenizer, premises[start:end], targets[start:end],
                            cfg, device)
        with amp:
            outputs = model(**enc, output_hidden_states=True)
        logits = outputs.logits
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        preds = logits.float().argmax(dim=-1).cpu().numpy()
        if remap is not None:
            preds = remap[preds]

        stacked = torch.stack(_layer_hidden_states(outputs), dim=1)  # [b,L,s,d]
        if pooling == "cls":
            pooled = stacked[:, :, 0, :]
        elif pooling == "eos":
            last = enc["attention_mask"].sum(dim=1) - 1
            idx = last.view(-1, 1, 1, 1).expand(-1, stacked.size(1), 1,
                                                stacked.size(3))
            pooled = stacked.gather(2, idx).squeeze(2)
        else:
            raise ValueError(f"unknown pooling: {pooling!r}")
        pooled = pooled.to(torch.float16).cpu().numpy()
        del outputs, stacked
        if start % (bs * 50) == 0:
            print(f"  [{desc}] {end}/{n}", flush=True)
        yield start, end, preds, pooled
