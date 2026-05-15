"""
gemma_logit_lens.py - Per-layer entropy + margin curve on Gemma 4 E2B-it.

Purpose
-------
Pick the 4 checkpoint layers that AMRSTrace will read on Gemma. The Qwen2.5
28-layer choice was [4, 10, 18, 24] (= 14% / 36% / 64% / 86% of depth). On
Gemma 4 E2B's 35 layers the analogous percentile positions are
[5, 13, 22, 30], but we want to verify empirically by tracing the entropy
and margin curves through the network.

Run:
    python gemma_logit_lens.py \
        --model_path J:/amr/models/gemma-4-E2B-it \
        --dataset ../data/r15_dataset.json \
        --n_probe 25 \
        --out ../note/gemma_logit_lens.json
"""

import argparse
import json
import sys

import torch

sys.stdout.reconfigure(encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n_probe", type=int, default=25,
                   help="number of questions to probe (sampled from the start)")
    p.add_argument("--out", required=True, help="output JSON with per-layer stats")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    dtype = torch.bfloat16
    device = args.device

    print(f"[Load] {args.model_path}", flush=True)
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, device_map=device,
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers   = model.model.language_model.layers
    norm_m   = model.model.language_model.norm
    lm_head  = model.lm_head
    n_layers = len(layers)
    print(f"  layers={n_layers}, hidden={model.config.text_config.hidden_size}", flush=True)

    dataset = json.load(open(args.dataset, encoding="utf-8"))
    probe = dataset[:args.n_probe]
    print(f"  probing {len(probe)} questions", flush=True)

    per_layer_margins = [[] for _ in range(n_layers)]
    per_layer_entropy = [[] for _ in range(n_layers)]
    per_question_correct = []

    for qi, item in enumerate(probe):
        question = item["question"]
        answer_key = item["answer_key"]

        msgs = [{"role": "user", "content": question}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp  = tok(text, return_tensors="pt", add_special_tokens=False).to(device)

        captured = {}

        def make_hook(idx):
            def hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                    captured[idx] = hs[0, -1, :].detach()
            return hook

        handles = [layers[L].register_forward_hook(make_hook(L)) for L in range(n_layers)]
        with torch.no_grad():
            model(input_ids=inp.input_ids)
            # gen answer for correctness label
            gen_ids = model.generate(input_ids=inp.input_ids, max_new_tokens=20, do_sample=False)
        for h in handles:
            h.remove()

        for L in range(n_layers):
            h = captured[L].to(dtype)
            logits = lm_head(norm_m(h.unsqueeze(0)))[0].float()
            v, _ = logits.topk(2)
            margin = (v[0] - v[1]).item()
            p_dist = torch.softmax(logits, dim=-1)
            entropy = -(p_dist * (p_dist + 1e-10).log()).sum().item()
            per_layer_margins[L].append(margin)
            per_layer_entropy[L].append(entropy)

        gen_tail = gen_ids[0][inp.input_ids.shape[1]:].tolist()
        answer = tok.decode(gen_tail, skip_special_tokens=True).strip()
        # also strip Gemma 4 turn markers if any
        for marker in ["<turn|>", "<|turn>"]:
            if marker in answer:
                answer = answer.split(marker)[0].strip()
        correct = answer_key.lower() in answer.lower()
        per_question_correct.append(correct)
        mark = "OK" if correct else "WR"
        print(f"  [{qi+1:02d}/{len(probe)}][{mark}] {question[:30]:30s} -> {answer[:20]!r}",
              flush=True)

    # ------------------------------------------------- aggregate
    def mean(xs):
        return sum(xs) / max(len(xs), 1)

    layer_margin_mean  = [mean(per_layer_margins[L]) for L in range(n_layers)]
    layer_entropy_mean = [mean(per_layer_entropy[L]) for L in range(n_layers)]

    n_correct = sum(per_question_correct)
    print(f"\n  Base-model accuracy on {len(probe)} probes: "
          f"{n_correct}/{len(probe)} = {100*n_correct/len(probe):.1f}%", flush=True)

    print(f"\n[Per-layer means]")
    print(f"  {'L':>3s} {'margin':>8s} {'entropy':>8s}")
    for L in range(n_layers):
        print(f"  {L:3d} {layer_margin_mean[L]:8.3f} {layer_entropy_mean[L]:8.3f}",
              flush=True)

    # Heuristic checkpoint pick: 14%, 36%, 64%, 86% of depth, rounded
    percentiles = [0.14, 0.36, 0.64, 0.86]
    picked = [round(p * (n_layers - 1)) for p in percentiles]
    print(f"\n[Heuristic checkpoint layers @ {percentiles}]: {picked}")
    print(f"  margins at those layers: {[round(layer_margin_mean[L], 3) for L in picked]}")
    print(f"  entropy at those layers: {[round(layer_entropy_mean[L], 3) for L in picked]}")

    # Save raw
    out = {
        "model_path":         args.model_path,
        "n_layers":           n_layers,
        "n_probe":            len(probe),
        "n_correct":          n_correct,
        "accuracy":           n_correct / len(probe),
        "layer_margin_mean":  layer_margin_mean,
        "layer_entropy_mean": layer_entropy_mean,
        "per_question_correct": per_question_correct,
        "heuristic_checkpoints": picked,
        "percentiles":        percentiles,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
