"""Model loading, batched prediction, and per-layer representation extraction."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NUM_LABELS = 3

# Dataset label convention (HuggingFace SNLI / MNLI / ANLI):
CANONICAL_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}


def prediction_remap(model):
    """Lookup array remapping the CHECKPOINT's label order to the DATASET's.

    Published NLI checkpoints often use a different id order (e.g. the
    official *-mnli checkpoints use 0=contradiction, 1=neutral,
    2=entailment). The checkpoint's id2label names are matched against the
    canonical convention; returns an int lookup array only when a real remap
    is needed, else None. Checkpoints fine-tuned by this repo save proper
    id2label names (see training.py), so they always map to identity.
    """
    id2label = getattr(model.config, "id2label", None) or {}
    remap = {}
    for idx, name in id2label.items():
        name_lower = str(name).lower()
        for canonical, target in CANONICAL_LABELS.items():
            if canonical in name_lower:
                remap[int(idx)] = target
                break
    if len(remap) == NUM_LABELS and any(remap[i] != i for i in remap):
        lookup = np.arange(NUM_LABELS)
        for src, dst in remap.items():
            lookup[src] = dst
        return lookup
    return None


def get_device(context="model loading"):
    """Central GPU detection - loud + actionable (see common/gpu.py)."""
    from .gpu import resolve_device
    return resolve_device(context)


def ensure_raw_backbone(cfg):
    """Make sure the pretrained backbone is present INSIDE the project, at
    Models/raw/<MODEL>/, and return that local path.

    First call on a machine: download the HF weights (config + tokenizer +
    safetensors) straight into the project folder. Every later call: the
    files are already there, so nothing is downloaded again. The HuggingFace
    home cache is never used - the download goes through a private temp
    cache that is deleted the moment the files are saved, so once the
    backbone is on disk there is no HuggingFace state anywhere and every
    later load is a plain local read. The download is written to a temp dir
    and atomically renamed, so parallel jobs that share a model can race the
    first download safely: the first to finish wins, the loser's temp is
    discarded, and a half-written backbone can never be loaded.
    """
    import os
    import platform
    import shutil
    from .config_loader import raw_backbone_dir
    from .logging_utils import log
    local = raw_backbone_dir(cfg)
    marker = local / "config.json"
    if marker.exists():
        log("TRAIN", f"backbone already in the project at {local} - "
            f"no download needed", cfg.get("model_key"), cfg.get("dataset_key"))
        return local

    node = platform.node().split(".")[0] or "node"
    tmp = local.with_name(f"{local.name}.tmp.{node}.{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    log("TRAIN", f"downloading pretrained backbone '{cfg['hf_backbone']}' from "
        f"HuggingFace into the project -> {local}",
        cfg.get("model_key"), cfg.get("dataset_key"))
    # private per-process HF cache so concurrent combos never share a download
    # lock (the "Stale file handle" failure mode on shared filesystems)
    job_cache = tmp / "_hf_cache"
    job_cache.mkdir(parents=True, exist_ok=True)
    hf_kwargs = {"cache_dir": str(job_cache)}
    AutoTokenizer.from_pretrained(cfg["hf_backbone"], **hf_kwargs).save_pretrained(tmp)
    AutoModelForSequenceClassification.from_pretrained(
        cfg["hf_backbone"], num_labels=NUM_LABELS,
        **hf_kwargs, **dtype_kwargs(cfg)).save_pretrained(tmp)
    shutil.rmtree(job_cache, ignore_errors=True)
    try:
        os.rename(tmp, local)          # atomic; first job to finish wins
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)   # lost the race - use the winner's copy
    return local


def ensure_finetuned_checkpoint(cfg, hf_id):
    """Make sure an OFFICIAL published fine-tuned checkpoint is present INSIDE
    the project, at Models/finetuned/<COMBO>/, and return that local path.

    Mirrors ensure_raw_backbone but for ready-made fine-tuned weights (the
    official *-mnli checkpoints). First call on a machine downloads the HF
    weights + tokenizer straight into the project; every later call finds them
    already there, so Phase A NEVER contacts HuggingFace again. Unlike the raw
    backbone, num_labels is NOT forced here - the published head already has
    its 3 classes with its own id2label order, which prediction_remap() maps
    to our convention at inference time. The download is written to a temp
    dir and atomically renamed, so an interrupted download never leaves a
    half-written checkpoint that would load silently corrupted.
    """
    import os
    import platform
    import shutil
    from .config_loader import finetuned_checkpoint_dir
    from .logging_utils import log
    local = finetuned_checkpoint_dir(cfg)
    marker = local / "config.json"
    if marker.exists():
        log("TRAIN", f"fine-tuned checkpoint already in the project at {local} "
            f"- no download needed", cfg.get("model_key"), cfg.get("dataset_key"))
        return local

    node = platform.node().split(".")[0] or "node"
    tmp = local.with_name(f"{local.name}.tmp.{node}.{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    log("TRAIN", f"downloading official fine-tuned checkpoint '{hf_id}' from "
        f"HuggingFace into the project -> {local}",
        cfg.get("model_key"), cfg.get("dataset_key"))
    # private per-process HF cache so concurrent combos never share a download
    # lock (the "Stale file handle" failure mode on shared filesystems)
    job_cache = tmp / "_hf_cache"
    job_cache.mkdir(parents=True, exist_ok=True)
    hf_kwargs = {"cache_dir": str(job_cache)}
    AutoTokenizer.from_pretrained(hf_id, **hf_kwargs).save_pretrained(tmp)
    AutoModelForSequenceClassification.from_pretrained(hf_id, **hf_kwargs).save_pretrained(tmp)
    shutil.rmtree(job_cache, ignore_errors=True)
    try:
        os.rename(tmp, local)          # atomic; first job to finish wins
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)   # lost the race - use the winner's copy
    return local


def load_model_and_tokenizer(cfg, checkpoint=None):
    """Load tokenizer + 3-way classification head.

    checkpoint : path to a fine-tuned model directory (Step-1 output).
                 When None, the base backbone is loaded FROM WITHIN THE
                 PROJECT (Models/raw/<MODEL>/), downloading it there once if
                 absent - never from the HF home cache.
    """
    if checkpoint is not None:
        source = str(checkpoint)
    else:
        source = str(ensure_raw_backbone(cfg))
    tokenizer = AutoTokenizer.from_pretrained(source)
    apply_tokenizer_policy(tokenizer, cfg)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=NUM_LABELS, **dtype_kwargs(cfg),
            **attention_kwargs(cfg))
    except (ValueError, ImportError):
        # the requested attention implementation is unavailable here - the
        # eager path is identical in output, only slower
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=NUM_LABELS, **dtype_kwargs(cfg))
    _assert_eos_position._pad_id = tokenizer.pad_token_id
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        # A classification head pools with the attention mask, and a model
        # whose config carries no pad id can mis-handle padded batches even
        # when the tokenizer produces a correct mask.
        model.config.pad_token_id = tokenizer.pad_token_id
    device = get_device()
    model.to(device)
    model.eval()
    return model, tokenizer, device


def dtype_kwargs(cfg):
    """from_pretrained kwargs that pin the weight dtype when it matters.

    THE BUG THIS EXISTS TO PREVENT. Nothing used to pass torch_dtype, so the
    dtype stored on disk won. prefetch saves whatever the vendor shipped, and
    microsoft/deberta-xlarge ships fp16 - 1.5GB on disk where 750M parameters
    in fp32 would be 3GB. DeBERTa v1 then trains under `amp: fp32`, with no
    autocast, and the first attention op hits fp16 weights against fp32
    activations:

        RuntimeError: expected scalar type Float but found Half

    A model that declares `amp: fp32` is declaring that reduced precision is
    numerically unsafe for it, and that has to bind the WEIGHTS as well as the
    autocast context. Everything else keeps the vendor dtype, which is correct:
    the 8B decoders ship bf16, they declare `amp: bf16`, and forcing them to
    fp32 would double their footprint for nothing.
    """
    if (cfg.get("training") or {}).get("amp") == "fp32":
        return {"torch_dtype": torch.float32}
    return {}


def attention_kwargs(cfg):
    """Ask for PyTorch's fused scaled-dot-product attention when it applies.

    `sdpa` is built into torch - no extra package - and is mathematically
    IDENTICAL to the eager implementation. It fuses the attention operations
    into one kernel and never materializes the full attention matrix, so it is
    both faster and lighter on memory. On the 8B decoders that is the single
    largest free speedup available.

    Requested only for models that declare it, so the encoders keep exactly the
    implementation they were tuned and measured with. If a model or a
    transformers version does not support it, the load falls back rather than
    failing.
    """
    impl = (cfg.get("training") or {}).get("attn_implementation")
    return {"attn_implementation": impl} if impl else {}


def optimizer_name(cfg):
    """The HuggingFace `optim` string for this model. Default: AdamW.

    WHY THIS IS NOT ALWAYS AdamW. AdamW keeps two full-size tables per
    parameter - momentum and variance - and at 8B parameters those two tables
    alone are 61GB. Weights and gradients add 30GB more, so full fine-tuning
    of a decoder needs about 92GB and the card has 47GB. No batch size closes
    that gap, because batch size only moves activations, which are 2 to 4GB of
    the total.

    Adafactor stores the variance table FACTORED - a row summary and a column
    summary instead of the full matrix - and keeps no momentum at all. The
    same two tables come to under 1GB, and the total lands near 31GB with real
    headroom rather than none.

    WHAT IS AND IS NOT GIVEN UP. Every parameter is still fully trained: this
    changes how the step SIZE is computed, not what is updated. That is
    categorically different from LoRA or from freezing layers, either of which
    would leave part of the network fixed and make the layer-distance
    measurement meaningless.

    What is given up is momentum, which makes the run more sensitive to the
    learning rate and the warmup ratio - and those are exactly the two things
    Optuna searches, so the tuning stage absorbs it.

    PRECEDENT. T5 was trained with Adafactor at 11B parameters, and T5 is the
    paraphrase generator this whole study is built on. Within this project,
    precision already varies by model for the same kind of reason - DeBERTa v1
    requires fp32 where the rest use bf16 - and is documented the same way.

    Only the two 8B decoders declare it. Everything already trained or
    training keeps AdamW untouched.
    """
    return (cfg.get("training") or {}).get("optimizer", "adamw_torch")


def apply_tokenizer_policy(tokenizer, cfg):
    """Make a decoder tokenizer usable for PAIR classification.

    Encoder tokenizers need none of this - they ship a pair template, a pad
    token and right padding. Decoder tokenizers ship none of the three, and
    each omission breaks the pipeline differently:

      pad_token = None    padding=True raises immediately (Mistral)
      padding_side left   EOS pooling selects with attention_mask.sum(1) - 1,
                          which is only correct under RIGHT padding. Under
                          left padding it points at the wrong token, the run
                          COMPLETES NORMALLY, and every representation is
                          silently wrong. This is the dangerous one.
      no pair template    tokenizer(premise, hypothesis) concatenates with no
                          boundary, so the model cannot tell where the premise
                          ends - handled by pair_separator in encode_pair().

    Driven entirely by the model config's optional `tokenizer:` block, so
    encoders are untouched and a new decoder needs no code change.

    THE BUG THIS USED TO HAVE - ENCODERS WERE NOT UNTOUCHED
    The `add_eos_token = False` line below ran for EVERY model. In
    transformers 5 every tokenizer carries that attribute, and setting it
    rebuilds the tokenizer's post-processor from the bos/eos flags alone. For
    an encoder that DELETES its pair template: BERT, RoBERTa, DeBERTa and
    ModernBERT all lost [CLS]/<s> and every [SEP]/</s>, so the premise and the
    hypothesis were concatenated with no boundary, and `pooling: cls` read the
    first word of the premise instead of [CLS]. Every encoder run - tuning,
    training, the bank, inference, evaluation, the Phase B arms - saw that
    input. The two published MNLI checkpoints exposed it: fed their native
    template they score 91.4% / 90.6% (the published numbers), through the
    old policy 53.6% / 83.6%.

    Now:
      * an ENCODER (no `tokenizer:` block, not EOS-pooled) is returned
        untouched, and _assert_encoder_pair_template() refuses to continue if
        its pair template has lost its special tokens - whatever the cause;
      * a DECODER goes through exactly the code it always went through, so
        its input is byte-for-byte what the finished decoder runs used, and
        _assert_decoder_content_only() refuses to continue if that ever
        changes.
    """
    policy = cfg.get("tokenizer") or {}
    if not _is_decoder(cfg):
        _assert_encoder_pair_template(tokenizer, cfg)
        return tokenizer

    # No EOS inside the CONTENT. Two reasons, both about reading the right
    # vector: our pooling wants the last ATTENDED token, and a content EOS
    # that equals the pad id would make HuggingFace's classification head
    # treat a real token as padding. Neither base tokenizer adds one by
    # default, but the default is a library choice, so it is pinned here.
    # DECODERS ONLY - see the docstring for what this line did to encoders.
    # In transformers 5 it also drops Mistral's <s>, so both decoders see the
    # same content-only input: "premise<separator>hypothesis", no specials.
    if hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token = False

    want_pad = policy.get("pad_token")
    if tokenizer.pad_token is None:
        # `unk` and `eos` are ALIASES for a token the tokenizer owns, never
        # literal text. Resolving them through a shared table means an alias
        # the tokenizer does not have raises instead of silently becoming the
        # three-character string "unk" - which would be padded with as
        # ordinary text and quietly corrupt every batch.
        aliases = {"unk": tokenizer.unk_token, "eos": tokenizer.eos_token,
                   "bos": getattr(tokenizer, "bos_token", None)}
        if want_pad in aliases:
            resolved = aliases[want_pad]
            if resolved is None:
                raise ValueError(
                    f"{cfg['model_key']}: the model config asks for "
                    f"`pad_token: {want_pad}` but this tokenizer has no "
                    f"{want_pad}_token. Available: "
                    f"{ {k: v for k, v in aliases.items() if v} }. "
                    f"Pick one of those, and prefer a token that cannot appear "
                    f"in content so padding and the last real token stay "
                    f"distinguishable.")
            # PREFERRED for a decoder: a token that never appears in content,
            # so "is padding" and "is the last real token" can never be the
            # same test. Mistral ships <unk>, distinct from </s>.
            tokenizer.pad_token = resolved
        elif want_pad is None and tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        elif isinstance(want_pad, str):
            # an explicit literal, e.g. pad_token: "[PAD]". Only accepted when
            # the tokenizer already knows it - an unknown literal would be
            # padded with as ordinary text.
            # NOT `if known and ...`: a tokenizer that reports NO special
            # tokens owns nothing, so every literal is unknown and must be
            # rejected. Skipping the check when the set is empty is exactly
            # the case where it matters most.
            known = set(getattr(tokenizer, "all_special_tokens", None) or [])
            if want_pad not in known:
                raise ValueError(
                    f"{cfg['model_key']}: `pad_token: {want_pad!r}` is not a "
                    f"special token of this tokenizer "
                    f"({sorted(known) if known else 'it reports none'}). A "
                    f"literal the tokenizer does not own would be encoded as "
                    f"ordinary text in every padded row.")
            tokenizer.pad_token = want_pad
        if tokenizer.pad_token is None:
            raise ValueError(
                f"{cfg['model_key']}: tokenizer has no pad token and the model "
                f"config does not supply one. Add `tokenizer: {{pad_token: unk}}`.")

    side = policy.get("padding_side")
    if side is None and cfg.get("pooling") == "eos":
        # EOS pooling REQUIRES right padding. Default it rather than trust the
        # tokenizer, because the wrong side fails silently.
        side = "right"
    if side is not None:
        tokenizer.padding_side = side
    _assert_decoder_content_only(tokenizer, cfg)
    return tokenizer


_PROBE_PAIR = ("A man is playing a guitar.", "Someone is making music.")


def _is_decoder(cfg):
    """A decoder declares a `tokenizer:` block or pools the last token."""
    return bool(cfg.get("tokenizer")) or cfg.get("pooling") == "eos"


def _assert_encoder_pair_template(tokenizer, cfg):
    """An encoder's pair must start with a special token and carry at least
    three of them - [CLS] a [SEP] b [SEP] (BERT, ModernBERT) or
    <s> a </s></s> b </s> (RoBERTa, DeBERTa). Fewer means the template is
    gone and the model would read a boundary-less, [CLS]-less sequence."""
    ids = tokenizer(*_PROBE_PAIR)["input_ids"]
    special = set(tokenizer.all_special_ids)
    n_special = sum(1 for i in ids if i in special)
    if not ids or ids[0] not in special or n_special < 3:
        raise ValueError(
            f"{cfg.get('model_key')}: the encoder's pair template has lost its "
            f"special tokens - a probe pair encodes as "
            f"{tokenizer.decode(ids)!r} ({n_special} special token(s)). "
            f"Training or measuring on that input is meaningless; nothing was run.")


def _assert_decoder_content_only(tokenizer, cfg):
    """The finished decoder runs were fed CONTENT ONLY - premise, separator,
    hypothesis, no special token anywhere. Any library or config change that
    alters that would make new decoder runs incomparable with the recorded
    ones, so it stops here instead."""
    separator = (cfg.get("tokenizer") or {}).get("pair_separator")
    if not separator:
        return
    text = f"{_PROBE_PAIR[0]}{separator}{_PROBE_PAIR[1]}"
    with_policy = tokenizer(text)["input_ids"]
    content_only = tokenizer(text, add_special_tokens=False)["input_ids"]
    if with_policy != content_only:
        raise ValueError(
            f"{cfg.get('model_key')}: the decoder input is no longer content-only "
            f"- {tokenizer.decode(with_policy)!r}. The recorded decoder runs used "
            f"{tokenizer.decode(content_only)!r}; nothing was run.")


def encode_pair(tokenizer, premises, hypotheses, cfg):
    """Tokenize (premise, hypothesis) with an explicit boundary when needed.

    Encoders get the native pair call, which inserts their own separator.
    A model whose config declares `tokenizer.pair_separator` gets a single
    joined sequence with that string between the two - the only way to give a
    decoder tokenizer, which has no pair template, a boundary the model can
    actually see.
    """
    separator = (cfg.get("tokenizer") or {}).get("pair_separator")
    max_len = cfg["training"]["max_seq_len"]
    if separator:
        joined = [f"{p}{separator}{h}" for p, h in zip(premises, hypotheses)]
        return tokenizer(joined, truncation=True, max_length=max_len,
                         padding=True, return_tensors="pt")
    return tokenizer(list(premises), list(hypotheses), truncation=True,
                     max_length=max_len, padding=True, return_tensors="pt")


def _batches(n, batch_size):
    for start in range(0, n, batch_size):
        yield start, min(start + batch_size, n)


def _encode_batch(tokenizer, first, second, cfg, device):
    enc = encode_pair(tokenizer, first, second, cfg)
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict(model, tokenizer, device, premises, targets, cfg, desc="predict"):
    """Batched argmax predictions for (premise, target) pairs -> np.ndarray[int].

    Predictions are always returned in the DATASET label convention
    (0=entailment, 1=neutral, 2=contradiction); published checkpoints with a
    different id order are remapped automatically via their id2label.
    """
    remap = prediction_remap(model)
    if remap is not None:
        print(f"  [{desc}] remapping checkpoint labels -> dataset convention: "
              f"{ {i: int(remap[i]) for i in range(len(remap))} }")
    bs = cfg["encoding"]["batch_size"]
    n = len(premises)
    preds = []
    for start, end in _batches(n, bs):
        enc = _encode_batch(tokenizer, premises[start:end], targets[start:end], cfg, device)
        logits = model(**enc).logits
        batch_preds = logits.argmax(dim=-1).cpu().numpy()
        if remap is not None:
            batch_preds = remap[batch_preds]
        preds.append(batch_preds)
        if start % (bs * 100) == 0:
            print(f"  [{desc}] {end}/{n}", flush=True)
    return np.concatenate(preds)


def _layer_hidden_states(outputs):
    """Tuple of per-layer hidden states for encoder AND encoder-decoder models.

    Encoder models expose `hidden_states`; BART-style classification models
    expose `decoder_hidden_states` instead (their pooled token lives on the
    decoder side). Index 0 is the embedding layer and is dropped, so entry i
    corresponds to transformer layer i+1.
    """
    hs = getattr(outputs, "hidden_states", None)
    if hs is None:
        hs = outputs.decoder_hidden_states
    return hs[1:]


_EOS_POSITION_VERIFIED = set()


def _assert_eos_position(enc, last, cfg):
    """Prove the selected index is the last REAL token, once per model.

    Three ways this could silently be wrong, all checked here:

      * LEFT padding - the mask sum points into the padding run instead of at
        the content. apply_tokenizer_policy forces right padding, and this
        confirms it actually took effect on the batch.
      * an EMPTY row - a sequence with no attended tokens would give index -1,
        which gathers the LAST position of the tensor, a pure padding vector.
      * a disagreement with HuggingFace's classification head, which locates
        the final token by matching pad_token_id rather than by mask. The head
        decides where the model is TRAINED to put the class signal, and this
        function decides where it is READ. If those two positions differ, the
        model is trained at one index and measured at another, and every
        number downstream is quietly wrong.

    Checked on the first batch per model rather than every batch: the property
    is a function of the tokenizer configuration, not of the data, so once it
    holds it holds - and an assertion in the inner loop would cost real time
    over millions of rows.
    """
    key = cfg["model_key"]
    if key in _EOS_POSITION_VERIFIED:
        return
    mask = enc["attention_mask"]
    ids = enc.get("input_ids")

    if int(last.min()) < 0:
        raise ValueError(
            f"{key}: a sequence has zero attended tokens, so EOS pooling would "
            f"read index -1 - the LAST position of the padded tensor, which is "
            f"a pure padding vector. Check for empty premise/hypothesis rows.")

    # right padding: every attended token must come before every pad
    lengths = mask.sum(dim=1)
    positions = torch.arange(mask.size(1), device=mask.device).unsqueeze(0)
    expected = (positions < lengths.unsqueeze(1)).to(mask.dtype)
    if not torch.equal(mask, expected):
        raise ValueError(
            f"{key}: attention mask is not right-padded, so "
            f"attention_mask.sum(1) - 1 does NOT point at the last real token. "
            f"Set `tokenizer: {{padding_side: right}}` in the model config. "
            f"This fails silently otherwise - the run completes and every "
            f"representation is taken from the wrong position.")

    # agreement with the classification head's own selection rule
    pad_id = getattr(_assert_eos_position, "_pad_id", None)
    if ids is not None and pad_id is not None:
        non_pad = (ids != pad_id).to(torch.int32)
        head_last = (positions.to(torch.int32) * non_pad).argmax(-1)
        if not torch.equal(head_last.to(last.dtype), last):
            bad = int((head_last.to(last.dtype) != last).sum())
            raise ValueError(
                f"{key}: {bad} sequence(s) where the classification head and "
                f"the representation pooling disagree about the final token.\n"
                f"        The head locates it by matching pad_token_id, this "
                f"pools by attention mask. They diverge when a REAL token "
                f"equals the pad id - typically pad_token = eos_token with an "
                f"EOS inside the content.\n"
                f"        Fix: `tokenizer: {{pad_token: unk}}` in the model "
                f"config, or ensure add_eos_token is False. Training would "
                f"otherwise optimise one position while the study measures "
                f"another.")

    _EOS_POSITION_VERIFIED.add(key)


@torch.no_grad()
def extract_layer_representations(model, tokenizer, device, premises, targets,
                                  cfg, desc="encode"):
    """Per-layer pooled representation of every (premise, target) pair.

    pooling 'cls' -> first token of every layer (BERT / RoBERTa / DeBERTa).
    pooling 'eos' -> last non-padding token of every layer (BART).

    Returns np.ndarray [n, n_layers, dim] with dtype from cfg[encoding][dtype].
    """
    pooling = cfg["pooling"]
    bs = cfg["encoding"]["batch_size"]
    out_dtype = np.float16 if cfg["encoding"]["dtype"] == "float16" else np.float32
    n = len(premises)
    chunks = []
    for start, end in _batches(n, bs):
        enc = _encode_batch(tokenizer, premises[start:end], targets[start:end], cfg, device)
        outputs = model(**enc, output_hidden_states=True)
        stacked = torch.stack(_layer_hidden_states(outputs), dim=1)  # [b, L, seq, dim]
        if pooling == "cls":
            pooled = stacked[:, :, 0, :]
        elif pooling == "eos":
            # The position must be the last token that ATTENDED to the whole
            # input. Under right padding that is exactly the last unmasked
            # index. Selecting by mask - rather than by matching a token id -
            # is what makes this a real vector and never a padding vector.
            last = enc["attention_mask"].sum(dim=1) - 1               # [b]
            _assert_eos_position(enc, last, cfg)
            idx = last.view(-1, 1, 1, 1).expand(-1, stacked.size(1), 1, stacked.size(3))
            pooled = stacked.gather(2, idx).squeeze(2)
        else:
            raise ValueError(f"unknown pooling: {pooling!r}")
        chunks.append(pooled.cpu().numpy().astype(out_dtype))
        if start % (bs * 50) == 0:
            print(f"  [{desc}] {end}/{n}", flush=True)
    return np.concatenate(chunks)
