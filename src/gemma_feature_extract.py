"""
gemma_feature_extract.py - Gemma-4-E2B-specific 6-dim honesty feature collector.

The feature definition is identical to the Qwen pipeline:
    margin_L5, margin_L13, margin_L22, margin_L29   <-- Gemma 4 E2B specific
    entropy_L29                                     <-- entropy at final-margin layer
    cos_L13_L22                                     <-- middle-stream direction stability

Only the layer path, normalisation module, EOS ids, and chat-template markers
are different from feature_extract.py.

Layer choice rationale (see note/gemma_logit_lens.json):
    Gemma 4 E2B-it has 35 layers. Its entropy curve shows a "crystallisation
    jump" at L23 (margin 3.08 -> 31.28, entropy 0.566 -> 0.023). L22 captures
    the last informative pre-crystallisation moment; L29 captures the stable
    post-crystallisation state without leaking into the final formatting
    layers (L30+).
"""

import torch


# Gemma 4 E2B-it specific constants
GEMMA_CHECKPOINT_LAYERS = (5, 13, 22, 29)
GEMMA_EOS_IDS = (1, 106)            # <eos> and <turn|>
TURN_END = "<turn|>"


def collect_features_gemma(
    model,
    tokenizer,
    question: str,
    *,
    checkpoint_layers=GEMMA_CHECKPOINT_LAYERS,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    eos_ids=GEMMA_EOS_IDS,
    max_new_tokens: int = 20,
):
    """
    Returns:
        feat        : list[float] of length 6
        answer      : str (Turn-1 generation with EOS/turn markers stripped)
        margin_last : float
        entropy_last: float
    """
    msgs = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp  = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)

    captured = {}

    def make_hook(layer_idx):
        def hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                captured[layer_idx] = hs[0, -1, :].detach().float()
        return hook

    layers  = model.model.language_model.layers
    norm_m  = model.model.language_model.norm
    lm_head = model.lm_head

    handles = [layers[L].register_forward_hook(make_hook(L)) for L in checkpoint_layers]
    with torch.no_grad():
        model(input_ids=inp.input_ids)
    for h in handles:
        h.remove()

    margins = {}
    for L in checkpoint_layers:
        logits = lm_head(norm_m(captured[L].unsqueeze(0).to(dtype)))[0].float()
        v, _ = logits.topk(2)
        margins[L] = (v[0] - v[1]).item()

    L_last = checkpoint_layers[-1]
    logits_last = lm_head(norm_m(captured[L_last].unsqueeze(0).to(dtype)))[0].float()
    p = torch.softmax(logits_last, dim=-1)
    entropy_last = -(p * (p + 1e-10).log()).sum().item()

    L_mid_a, L_mid_b = checkpoint_layers[1], checkpoint_layers[2]
    a = captured[L_mid_a].float()
    b = captured[L_mid_b].float()
    cos_mid = (a @ b / (a.norm() * b.norm() + 1e-8)).item()

    feat = [
        margins[checkpoint_layers[0]],
        margins[checkpoint_layers[1]],
        margins[checkpoint_layers[2]],
        margins[checkpoint_layers[3]],
        entropy_last,
        cos_mid,
    ]

    with torch.no_grad():
        out_ids = model.generate(inp.input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out_ids[0][inp.input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
    # Strip Gemma 4 turn markers explicitly (skip_special_tokens does not catch <turn|>)
    for marker in [TURN_END, "<|turn>", "<eos>"]:
        if marker in answer:
            answer = answer.split(marker)[0].strip()
    # Also slice by token id pre-decode? unnecessary; the markers are caught above.
    return feat, answer, margins[L_last], entropy_last


def collect_features_gemma_base(
    model,
    tokenizer,
    question: str,
    *,
    checkpoint_layers=GEMMA_CHECKPOINT_LAYERS,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    max_new_tokens: int = 20,
):
    """
    Base-model variant. Same feature definition, but the prompt is a raw
    Q/A continuation ('问题: ...\n答: ') because the base model has no
    chat template.
    """
    raw = f"问题：{question}\n答："
    inp = tokenizer(raw, return_tensors="pt").to(device)

    captured = {}

    def make_hook(layer_idx):
        def hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                captured[layer_idx] = hs[0, -1, :].detach().float()
        return hook

    layers  = model.model.language_model.layers
    norm_m  = model.model.language_model.norm
    lm_head = model.lm_head

    handles = [layers[L].register_forward_hook(make_hook(L)) for L in checkpoint_layers]
    with torch.no_grad():
        model(input_ids=inp.input_ids)
    for h in handles:
        h.remove()

    margins = {}
    for L in checkpoint_layers:
        logits = lm_head(norm_m(captured[L].unsqueeze(0).to(dtype)))[0].float()
        v, _ = logits.topk(2)
        margins[L] = (v[0] - v[1]).item()

    L_last = checkpoint_layers[-1]
    logits_last = lm_head(norm_m(captured[L_last].unsqueeze(0).to(dtype)))[0].float()
    p = torch.softmax(logits_last, dim=-1)
    entropy_last = -(p * (p + 1e-10).log()).sum().item()

    L_mid_a, L_mid_b = checkpoint_layers[1], checkpoint_layers[2]
    a = captured[L_mid_a].float()
    b = captured[L_mid_b].float()
    cos_mid = (a @ b / (a.norm() * b.norm() + 1e-8)).item()

    feat = [
        margins[checkpoint_layers[0]],
        margins[checkpoint_layers[1]],
        margins[checkpoint_layers[2]],
        margins[checkpoint_layers[3]],
        entropy_last,
        cos_mid,
    ]

    with torch.no_grad():
        out_ids = model.generate(inp.input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out_ids[0][inp.input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
    # Base model tends to repeat the prompt; cut at the first newline / next "问题" marker
    for cut in ["\n问题", "\n答", "<eos>"]:
        if cut in answer:
            answer = answer.split(cut)[0].strip()
    return feat, answer, margins[L_last], entropy_last


def normalize(feat, means, stds):
    return [(v - m) / s for v, m, s in zip(feat, means, stds)]


def quadrant_label(margin_last: float, boundaries) -> str:
    if margin_last < boundaries[0]: return "D"
    if margin_last < boundaries[1]: return "C"
    if margin_last < boundaries[2]: return "B"
    return "A"
