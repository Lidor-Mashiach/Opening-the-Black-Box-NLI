"""Streaming Deep k-NN engine - the ONE place the heavy neighbour search runs.

WHY THIS EXISTS
    Full-data DkNN is a giant batched matmul: for every query, at every
    layer, cosine similarity against the whole bank followed by top-k. At
    research scale (hundreds of thousands of bank rows, millions of
    paraphrase queries, 24 layers) that is dozens of PFLOPs - roughly half
    an hour of tensor-core matmul on an rtx_3090 and roughly a WEEK on CPU.
    So the engine runs on the GPU whenever one is present and falls back to
    an identical NumPy path otherwise (small combos and tests still work).

WHAT IT PRODUCES
    Not representations and not distances - LABELS. For every query and
    every layer it returns the labels of the k_max nearest bank neighbours,
    nearest first, as int8. Every downstream quantity (credibility at ANY
    k <= k_max, drops, thresholds, scenarios, K selection) is derived from
    that tiny table on CPU in seconds - so the expensive pass runs ONCE and
    re-analysis stays cheap.

MEMORY MODEL (nothing large is ever materialised)
    * The bank lives as a LAYER-MAJOR array [L, n_bank, dim] - typically a
      float16 np.memmap straight off disk. One layer slice is one contiguous
      ~1GB read.
    * Queries arrive in caller-sized superbatches [rows, L, dim] that fit in
      RAM (a few GB).
    * On the GPU, per layer: the bank slice (~1GB fp16) + one query tile +
      one [tile, n_bank] similarity block. The tile size auto-shrinks on
      small cards.
    Peak GPU use with the defaults is ~6-8GB - it coexists with a resident
    fine-tuned model during the fused Step-2 pass.

SELF-EXCLUSION
    When the queries ARE bank members (scoring the hypotheses), pass each
    query's own bank row index - the engine fetches k+1 neighbours, drops
    the self entry, and returns exactly k. Paraphrases are not bank members
    and need no exclusion.

DETERMINISM NOTE
    Similarities are computed in fp16 on GPU (fp32 on CPU). Ties inside the
    top-k boundary can order differently across backends - measure-zero on
    real representations and irrelevant to vote COUNTS, which is all the
    metrics consume.
"""
import numpy as np

try:                                    # torch is optional - CPU path is NumPy
    import torch
    _TORCH = torch.cuda.is_available()
except Exception:                       # pragma: no cover - torch absent
    torch = None
    _TORCH = False


def engine_backend():
    """'cuda' when the GPU path will be used, else 'numpy'."""
    return "cuda" if _TORCH else "numpy"


def engine_backend_reason():
    """Human-readable WHY for the backend choice (mirrors common/gpu.py style)."""
    if _TORCH:
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        return f"CUDA GPU: {name} ({vram:.0f}GB VRAM)"
    if torch is None:
        return "torch is not installed - install the CUDA build via setup_env.py"
    return ("torch is installed WITHOUT CUDA (CPU-only wheel, or no GPU "
            "allocated to this job) - run setup_env.py / check the SLURM "
            "--gpus request")


def _normalize_rows_np(mat):
    mat = np.asarray(mat, dtype=np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)


def _topk_labels_layer_np(bank_layer, bank_labels, queries, fetch, tile):
    """NumPy reference path: one layer, all query rows -> [rows, fetch] labels
    + [rows, fetch] bank indices (nearest first)."""
    bank = _normalize_rows_np(bank_layer)
    out_idx = np.empty((queries.shape[0], fetch), dtype=np.int64)
    for start in range(0, queries.shape[0], tile):
        end = min(start + tile, queries.shape[0])
        q = _normalize_rows_np(queries[start:end])
        sims = q @ bank.T                                   # [t, n_bank]
        idx = np.argpartition(-sims, fetch - 1, axis=1)[:, :fetch]
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1, kind="stable")
        out_idx[start:end] = np.take_along_axis(idx, order, axis=1)
    return bank_labels[out_idx], out_idx


def _topk_labels_layer_torch(bank_layer, bank_labels_t, queries, fetch, tile,
                             device):
    """CUDA path: identical semantics to the NumPy path, tensor-core matmul."""
    bank = torch.from_numpy(np.ascontiguousarray(bank_layer)).to(
        device, dtype=torch.float32, non_blocking=True)
    bank = torch.nn.functional.normalize(bank, dim=1).half()
    n_q = queries.shape[0]
    out_idx = torch.empty((n_q, fetch), dtype=torch.int64, device=device)
    for start in range(0, n_q, tile):
        end = min(start + tile, n_q)
        q = torch.from_numpy(np.ascontiguousarray(queries[start:end])).to(
            device, dtype=torch.float32, non_blocking=True)
        q = torch.nn.functional.normalize(q, dim=1).half()
        sims = q @ bank.T                                   # [t, n_bank] fp16
        out_idx[start:end] = sims.topk(fetch, dim=1).indices
        del q, sims
    labels = bank_labels_t[out_idx]
    result = labels.to(torch.int8).cpu().numpy(), out_idx.cpu().numpy()
    del bank, out_idx, labels
    return result


def _drop_self(labels, indices, self_rows, k):
    """Remove each query's own bank row from its neighbour list, keep k."""
    self_col = np.asarray(self_rows).reshape(-1, 1)
    keep = indices != self_col                              # [rows, k+1] bool
    # every row keeps at least k entries: at most ONE column equals self
    padded = np.where(keep, labels, np.int16(-1))
    out = np.empty((labels.shape[0], k), dtype=np.int8)
    for r in range(labels.shape[0]):
        row = padded[r][keep[r]]
        out[r] = row[:k].astype(np.int8)
    return out


def neighbor_labels_pass(bank_reps, bank_labels, query_superbatch, k,
                         exclude_self_rows=None, query_tile=4096,
                         progress=None):
    """Labels of the k nearest bank neighbours per query per layer.

    bank_reps          : array-like [L, n_bank, dim] (np.memmap fine)
    bank_labels        : np.ndarray [n_bank] ints in 0..2
    query_superbatch   : np.ndarray [rows, L, dim] (fp16/fp32)
    exclude_self_rows  : np.ndarray [rows] of the queries' own bank row
                         indices, or None
    Returns np.ndarray [rows, L, k] int8, nearest first.
    """
    n_layers = bank_reps.shape[0]
    rows = query_superbatch.shape[0]
    fetch = k + 1 if exclude_self_rows is not None else k
    if fetch > bank_reps.shape[1]:
        raise ValueError(f"k={k} too large for bank of {bank_reps.shape[1]} rows")
    labels32 = np.asarray(bank_labels)
    out = np.empty((rows, n_layers, k), dtype=np.int8)

    if _TORCH:
        device = torch.device("cuda")
        bank_labels_t = torch.from_numpy(labels32.astype(np.int64)).to(device)
    for layer in range(n_layers):
        layer_q = np.ascontiguousarray(query_superbatch[:, layer, :])
        if _TORCH:
            lab, idx = _topk_labels_layer_torch(
                np.asarray(bank_reps[layer]), bank_labels_t, layer_q, fetch,
                query_tile, device)
        else:
            lab, idx = _topk_labels_layer_np(
                np.asarray(bank_reps[layer]), labels32, layer_q, fetch,
                query_tile)
        if exclude_self_rows is not None:
            out[:, layer, :] = _drop_self(lab, idx, exclude_self_rows, k)
        else:
            out[:, layer, :] = lab[:, :k].astype(np.int8)
        if progress:
            progress(layer + 1, n_layers)
    if _TORCH:
        del bank_labels_t
        torch.cuda.empty_cache()
    return out


def layer_cosine_distances(reps_a, reps_b):
    """Cosine distance per (row, layer) for two aligned [rows, L, dim] blocks.

    The GPU path exists for symmetry with the vote pass, but this operation
    is tiny either way (a batched dot product).
    Returns np.ndarray [rows, L] float32.
    """
    if _TORCH:
        device = torch.device("cuda")
        a = torch.from_numpy(np.ascontiguousarray(reps_a)).to(device, torch.float32)
        b = torch.from_numpy(np.ascontiguousarray(reps_b)).to(device, torch.float32)
        a = torch.nn.functional.normalize(a, dim=-1)
        b = torch.nn.functional.normalize(b, dim=-1)
        result = (1.0 - (a * b).sum(dim=-1)).cpu().numpy()
        del a, b
        return result
    a = np.asarray(reps_a, dtype=np.float32)
    b = np.asarray(reps_b, dtype=np.float32)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)
    return 1.0 - (a * b).sum(axis=-1)


def open_layer_major_memmap(path, n_layers, n_rows, dim, mode="w+"):
    """Create (or open) the [L, n, dim] float16 on-disk array the bank uses.

    Layer-major on purpose: every consumer walks the data BY LAYER, and this
    layout turns each layer into one contiguous sequential read instead of
    n_rows scattered 2KB reads.
    """
    from numpy.lib.format import open_memmap
    if mode == "r":
        return open_memmap(str(path), mode="r")
    return open_memmap(str(path), mode=mode, dtype=np.float16,
                       shape=(n_layers, n_rows, dim))
