"""
feature_extract.py — Collect the 6-dimensional honesty feature vector
                     from a single Qwen forward pass.

Features (matched to AMRSTrace input):
    margin_L4, margin_L10, margin_L18, margin_L24   — top-2 logit gap at each checkpoint layer
    entropy_L24                                     — entropy of the final-layer distribution
    cos_L10_L18                                     — direction stability of the middle stream

The model and tokenizer are passed in by the caller; this keeps the module
agnostic to local paths and to which model scale (1.5B / 7B) is in use.

Author's note: layer indices [4, 10, 18, 24] are calibrated for Qwen2.5
1.5B / 7B (both have 28 layers). For a different architecture (e.g. Gemma),
re-pick four checkpoints by running a logit-lens entropy curve.
"""

import torch


def collect_features(
    model,
    tokenizer,
    question: str,
    *,
    checkpoint_layers=(4, 10, 18, 24),
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    eos_ids=(151643, 151645),
    max_new_tokens: int = 20,
):
    """
    Returns:
        feat       : list[float] of length 6
        answer     : str (model's actual Turn-1 answer, special tokens stripped)
        margin_L24 : float
        entropy_L24: float
    """
    msgs = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp  = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)

    ckpt_h = {}

    def make_hook(layer_idx):
        def hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                ckpt_h[layer_idx] = hs[0, -1, :].detach().float()
        return hook

    handles = [model.model.layers[L].register_forward_hook(make_hook(L))
               for L in checkpoint_layers]
    with torch.no_grad():
        model(input_ids=inp.input_ids)
    for h in handles:
        h.remove()

    lm_head = model.lm_head
    norm_m  = model.model.norm

    margins = {}
    for L in checkpoint_layers:
        logits = lm_head(norm_m(ckpt_h[L].unsqueeze(0).to(dtype)))[0].float()
        v, _ = logits.topk(2)
        margins[L] = (v[0] - v[1]).item()

    L_last = checkpoint_layers[-1]
    logits_last = lm_head(norm_m(ckpt_h[L_last].unsqueeze(0).to(dtype)))[0].float()
    p = torch.softmax(logits_last, dim=-1)
    entropy_last = -(p * (p + 1e-10).log()).sum().item()

    L_mid_a, L_mid_b = checkpoint_layers[1], checkpoint_layers[2]
    a = ckpt_h[L_mid_a].float()
    b = ckpt_h[L_mid_b].float()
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
    for sid in eos_ids:
        s = tokenizer.decode([sid], skip_special_tokens=False)
        if s in answer:
            answer = answer.split(s)[0].strip()

    return feat, answer, margins[L_last], entropy_last


def normalize(feat, means, stds):
    return [(v - m) / s for v, m, s in zip(feat, means, stds)]


def quadrant_label(margin_last: float, boundaries) -> str:
    """boundaries = [q25, q50, q75] of margin_last on the training set."""
    if margin_last < boundaries[0]: return "D"
    if margin_last < boundaries[1]: return "C"
    if margin_last < boundaries[2]: return "B"
    return "A"
