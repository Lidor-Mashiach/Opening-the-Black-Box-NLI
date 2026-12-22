"""Step-2 (fused): run every (premise, paraphrase) pair through the model
ONCE and derive everything downstream needs on the spot.

One streamed forward pass per paraphrase yields BOTH the prediction and the
pooled per-layer representations. The representations never touch disk:
they are consumed immediately, in bounded superbatches, by

    1. the GPU k-NN vote pass against the hypothesis bank - the labels of
       the k_max nearest bank neighbours per layer (int8, tiny), from which
       credibility at ANY k <= k_max is later derived on CPU;
    2. the per-layer cosine distance against the row's own hypothesis
       representation (gathered from the bank).

The same job then scores the HYPOTHESES themselves against the bank (their
own row self-excluded), streaming the bank memmap in superbatches - so every
neighbour table Step-3 needs exists when this step ends, and Step-3 stays a
pure-CPU analysis.

Input - the DATASET-level paraphrase bank
    Datasets/<dataset>/paraphrases/paraphrase_bank.csv, intersected with
    THIS model's correct-only set (Runtime-Data train_correct.csv), so
    "label == the model's hypothesis prediction" holds by construction.

Outputs
    Runtime-Data/<M>/<D>/paraphrases_used.csv        the per-model bank copy
    Runtime-Data/<M>/<D>/para_neighbor_labels.npy    int8  [n_rows, L, k_max]
    Runtime-Data/<M>/<D>/para_layer_distances.npy    fp16  [n_rows, L]
    Runtime-Data/<M>/<D>/para_pair_ids.npy           source hypothesis per row
    Runtime-Data/<M>/<D>/para_para_idx.npy           paraphrase index per row
    Runtime-Data/<M>/<D>/para_preds.npy              model prediction per row
    Runtime-Data/<M>/<D>/para_hypo_rows.npy          bank row per row
    Runtime-Data/<M>/<D>/hypo_neighbor_labels.npy    int8  [n_hypo, L, k_max]
    Runtime-Data/<M>/<D>/hypo_vote_rows.npy          bank row per hypo table row
    Step-2 results/<COMBO>/paraphrase_predictions.csv + inference_stats.json

When the bank does not exist yet the step SKIPS gracefully - build it ONCE
with setup-files/Paraphrase-Generator/generate_paraphrases.py (the main
runner checks this up front and exits with the exact command).
"""
import json

import numpy as np
import pandas as pd

from . import model_utils, rep_stream
from .config_loader import (bank_dir, encoded_dir, filtered_dir, load_config,
                            paraphrase_bank_csv, resolve_checkpoint,
                            step_results_dir)
from .dknn_engine import (engine_backend, engine_backend_reason,
                          layer_cosine_distances, neighbor_labels_pass)
from .encoding import load_bank
from .logging_utils import log

STEP_DIRNAME = "Step-2_Paraphrase-Inference"
REQUIRED_COLUMNS = ("pair_id", "premise", "paraphrase", "label")

PARA_VOTES_FILE = "para_neighbor_labels.npy"
PARA_DIST_FILE = "para_layer_distances.npy"
PARA_IDS_FILE = "para_pair_ids.npy"
PARA_IDX_FILE = "para_para_idx.npy"
PARA_PREDS_FILE = "para_preds.npy"
PARA_HROWS_FILE = "para_hypo_rows.npy"
HYPO_VOTES_FILE = "hypo_neighbor_labels.npy"
HYPO_ROWS_FILE = "hypo_vote_rows.npy"


def _open_out(path, shape, dtype):
    from numpy.lib.format import open_memmap
    return open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def run_paraphrase_inference(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    bank_path = paraphrase_bank_csv(cfg)
    if not bank_path.exists():
        print(f"[step-2] SKIP {model_key} x {dataset_key}: no paraphrase bank at\n"
              f"         {bank_path}\n"
              f"         Build it once with setup-files/Paraphrase-Generator/generate_paraphrases.py "
              f"(see Datasets/{cfg['dir']}/paraphrases/README.md).")
        return False
    filtered_path = filtered_dir(cfg) / "train_correct.csv"
    if not filtered_path.exists():
        raise FileNotFoundError(f"missing {filtered_path} - run Step-1 "
                                f"build_filtered_dataset.py first")

    # keep_default_na=False is REQUIRED: pandas otherwise turns the strings
    # "None", "NA", "N/A", "null", "nan" and "" into float NaN, and a
    # paraphrase that genuinely IS one of those words would reach the
    # tokenizer as a float. Filling them in afterwards would silently
    # rewrite the text - this keeps every row exactly as the bank has it.
    df = pd.read_csv(bank_path, keep_default_na=False)
    for column in ("premise", "hypothesis", "paraphrase"):
        if column in df.columns:
            df[column] = df[column].astype(str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{bank_path} is missing columns: {missing}")
    if "para_idx" not in df.columns:
        df["para_idx"] = df.groupby("pair_id").cumcount()

    # intersect the shared bank with THIS model's correct-only hypotheses
    correct_ids = set(pd.read_csv(filtered_path, usecols=["pair_id"],
                                  keep_default_na=False)["pair_id"]
                      .astype(str).unique())
    pool_hypotheses = df["pair_id"].nunique()
    df = df[df["pair_id"].astype(str).isin(correct_ids)].reset_index(drop=True)
    log("INFER", f"shared bank: {pool_hypotheses} hypotheses -> "
        f"{df['pair_id'].nunique()} classified correctly by this model "
        f"({len(df)} paraphrase rows enter)", model_key, dataset_key)

    used_csv = encoded_dir(cfg) / "paraphrases_used.csv"
    used_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(used_csv, index=False)
    log("INFER", f"per-model paraphrase copy written -> {used_csv}",
        model_key, dataset_key)

    # ---- the hypothesis bank (layer-major memmap) + row lookup -----------
    bank_reps, bank_labels, bank_ids = load_bank(cfg)
    bank_index = {pid: i for i, pid in enumerate(bank_ids)}
    hypo_rows_all = np.array([bank_index.get(str(p), -1) for p in df["pair_id"]])
    if (hypo_rows_all < 0).any():
        n_drop = int((hypo_rows_all < 0).sum())
        log("WARN", f"dropping {n_drop} paraphrase rows whose hypothesis is "
            f"not a bank member (capped bank?)", model_key, dataset_key)
        keep = hypo_rows_all >= 0
        df = df[keep].reset_index(drop=True)
        hypo_rows_all = hypo_rows_all[keep]

    k_max = int(max(cfg["dknn"]["k_values"]))
    sb_rows = int(cfg["dknn"].get("superbatch_rows", 65536))
    tile = int(cfg["dknn"].get("query_tile", 4096))
    n_rows = len(df)
    n_layers = bank_reps.shape[0]
    log("INFER", f"fused pass ({engine_backend()} k-NN engine): {n_rows} rows, "
        f"{n_layers} layers, k_max={k_max}, superbatch={sb_rows}, tile={tile}",
        model_key, dataset_key)
    log("INFER", f"k-NN backend: {engine_backend_reason()}", model_key, dataset_key)
    if engine_backend() != "cuda":
        log("WARN", "the k-NN vote pass is running on the NumPy fallback - at "
            "full research scale this is DAYS instead of under an hour. Check "
            "the [DEVICE] banner above and the job's GPU allocation.",
            model_key, dataset_key)

    out_encoded = bank_dir(cfg)          # the .npy tables - one job only
    (out_encoded / "paraphrases.npz").unlink(missing_ok=True)   # legacy format
    para_votes = _open_out(out_encoded / PARA_VOTES_FILE,
                           (n_rows, n_layers, k_max), np.int8)
    para_dist = _open_out(out_encoded / PARA_DIST_FILE,
                          (n_rows, n_layers), np.float16)
    preds_all = np.empty(n_rows, dtype=np.int64)

    ckpt = resolve_checkpoint(cfg)
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=ckpt)

    # ---- fused streaming: forward -> (preds, reps) -> votes + distances --
    premises = df["premise"].tolist()
    paraphrases = df["paraphrase"].tolist()

    # ONE superbatch buffer, allocated once and filled in place.
    #
    # This used to append every streamed batch to a list and np.concatenate
    # the list at flush time. Concatenate builds a NEW array while the list
    # is still alive, and the list stayed referenced through the whole flush
    # - so two full copies of the superbatch lived at once. At 36 layers and
    # 4096 dims that is 18GB twice, which is what put the 8B decoders over
    # their memory limit. Filling a preallocated buffer holds ONE copy and
    # never builds the second. The values written are identical.
    #
    # The slack of one encoding batch covers a final batch that crosses the
    # superbatch boundary.
    dim = bank_reps.shape[2]
    enc_bs = int(cfg["encoding"]["batch_size"])
    sb_buf = np.empty((sb_rows + enc_bs, n_layers, dim), dtype=np.float16)
    fill, flush_start = 0, 0

    def _flush(start, sb):
        rows = slice(start, start + sb.shape[0])
        para_votes[rows] = neighbor_labels_pass(
            bank_reps, bank_labels, sb, k_max, query_tile=tile)
        # distances in bounded chunks: [chunk, L, dim] fp32 x2 stays ~1.5GB
        for cs in range(0, sb.shape[0], 8192):
            ce = min(cs + 8192, sb.shape[0])
            h_rows = hypo_rows_all[start + cs:start + ce]
            # filled layer by layer - a list of 36 layer copies followed by
            # np.stack held every layer twice
            h_reps = np.empty((ce - cs, n_layers, dim), dtype=np.float16)
            for l in range(n_layers):
                h_reps[:, l, :] = bank_reps[l][h_rows]
            para_dist[start + cs:start + ce] = layer_cosine_distances(
                h_reps, sb[cs:ce]).astype(np.float16)
        print(f"  [fused] votes+distances done through row "
              f"{start + sb.shape[0]}/{n_rows}", flush=True)

    for start, end, preds, pooled in rep_stream.iter_predictions_and_reps(
            model, tokenizer, device, premises, paraphrases, cfg,
            desc="para-fused"):
        preds_all[start:end] = preds
        n = pooled.shape[0]
        sb_buf[fill:fill + n] = pooled
        fill += n
        del pooled
        if fill >= sb_rows:
            _flush(flush_start, sb_buf[:fill])
            flush_start += fill
            fill = 0
    if fill:
        _flush(flush_start, sb_buf[:fill])
    del sb_buf
    para_votes.flush()
    para_dist.flush()

    np.save(out_encoded / PARA_IDS_FILE, df["pair_id"].to_numpy(dtype=str))
    np.save(out_encoded / PARA_IDX_FILE, df["para_idx"].to_numpy())
    np.save(out_encoded / PARA_PREDS_FILE, preds_all)
    np.save(out_encoded / PARA_HROWS_FILE, hypo_rows_all)

    # ---- hypothesis votes: bank-vs-bank, self-excluded -------------------
    unique_rows = np.unique(hypo_rows_all)
    log("INFER", f"hypothesis credibility votes: {len(unique_rows)} bank rows "
        f"(self-excluded)", model_key, dataset_key)
    hypo_votes = _open_out(out_encoded / HYPO_VOTES_FILE,
                           (len(unique_rows), n_layers, k_max), np.int8)
    for start in range(0, len(unique_rows), sb_rows):
        rows = unique_rows[start:start + sb_rows]
        # filled layer by layer, for the same reason as the fused buffer
        sb = np.empty((len(rows), n_layers, dim), dtype=np.float16)
        for l in range(n_layers):
            sb[:, l, :] = bank_reps[l][rows]
        hypo_votes[start:start + len(rows)] = neighbor_labels_pass(
            bank_reps, bank_labels, sb, k_max,
            exclude_self_rows=rows, query_tile=tile)
        print(f"  [hypo-votes] {min(start + sb_rows, len(unique_rows))}"
              f"/{len(unique_rows)}", flush=True)
    hypo_votes.flush()
    np.save(out_encoded / HYPO_ROWS_FILE, unique_rows)

    # ---- Step-2 result files (same contract as always) -------------------
    labels = df["label"].to_numpy()
    consistent = preds_all == labels               # hypothesis pred == gold by design
    strict_flip = ((labels == 0) & (preds_all == 2)) | ((labels == 2) & (preds_all == 0))

    out_results = step_results_dir(STEP_DIRNAME, cfg)
    out_results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "pair_id": df["pair_id"],
        "para_idx": df["para_idx"],
        "hypothesis_pred": labels,                 # = gold label (correct-only design)
        "paraphrase_pred": preds_all,
        "consistent": consistent.astype(int),
        "strict_flip": strict_flip.astype(int),
    }).to_csv(out_results / "paraphrase_predictions.csv", index=False)

    stats = {
        "model": model_key,
        "dataset": dataset_key,
        "paraphrase_rows": int(len(df)),
        "hypotheses": int(df["pair_id"].nunique()),
        "consistent_share": float(consistent.mean()),
        "strict_flip_share": float(strict_flip.mean()),
        "k_max": k_max,
        "knn_backend": engine_backend(),
    }
    with open(out_results / "inference_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log("INFER", f"consistent share: {stats['consistent_share']:.4f}",
        model_key, dataset_key)
    return True