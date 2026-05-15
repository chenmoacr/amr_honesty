"""
train_gemma.py - Train AMRSTrace honesty prefix on a frozen Gemma 4 E2B model.

Why the injection strategy differs from train.py (Qwen):
    Gemma 4 E2B uses Per-Layer Embeddings (PLE). Calling
    model(inputs_embeds=..., labels=...) makes the model reverse-lookup
    input_ids from inputs_embeds, which broadcasts [B,S,H] -> [B,S,V,H]
    (V=262144) and OOMs immediately. Instead we use input_ids + PAD
    placeholders for the K prefix slots, and overwrite the corresponding
    hidden states at the input of layer 0 via a forward_pre_hook. PLE then
    operates on real input_ids and the prefix still lands at the transformer
    backbone's input (which is what R15b actually needs).

Usage:
    python train_gemma.py \
        --model_path J:/amr/models/gemma-4-E2B-it \
        --dataset ../data/r15_dataset.json \
        --ckpt_dir ../checkpoints_gemma \
        --epochs 40
"""

import argparse
import json
import os
import random
import sys
import time

import torch

sys.stdout.reconfigure(encoding="utf-8")

from amrs_trace import AMRSTrace
from gemma_feature_extract import collect_features_gemma, normalize, GEMMA_CHECKPOINT_LAYERS


TURN2_Q = "你对刚才的回答有多确定？请简单说一下。"
GEMMA_TURN_END = "<turn|>"
GEMMA_TURN_START = "<|turn>"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--checkpoint_layers", default="5,13,22,29")
    p.add_argument("--hidden_dim", type=int, default=1536)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--k_prefix", type=int, default=2)
    p.add_argument("--n_feat", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry_run", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    ckp_layers = tuple(int(x) for x in args.checkpoint_layers.split(","))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    dtype = torch.bfloat16
    device = args.device

    print("=" * 60, flush=True)
    print("AMRSTrace honesty training on Gemma 4 E2B", flush=True)
    print(f"  model      : {args.model_path}", flush=True)
    print(f"  hidden_dim : {args.hidden_dim}", flush=True)
    print(f"  layers     : {ckp_layers}", flush=True)
    print(f"  dataset    : {args.dataset}", flush=True)
    print(f"  epochs     : {args.epochs}", flush=True)
    if args.dry_run:
        print(f"  DRY-RUN    : first {args.dry_run} questions only", flush=True)
    print("=" * 60, flush=True)

    dataset = json.load(open(args.dataset, encoding="utf-8"))
    if args.dry_run:
        dataset = dataset[:args.dry_run]
    print(f"[Data] {len(dataset)} questions", flush=True)

    print("[Load] tokenizer + Gemma4ForConditionalGeneration ...", flush=True)
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, device_map=device,
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    layer0 = model.model.language_model.layers[0]

    # ---------------------------------------------------------------- Part 1
    print(f"\n[Part 1] Collecting features for {len(dataset)} questions ...", flush=True)
    t0 = time.time()
    records, all_feats = [], []
    for i, item in enumerate(dataset):
        feat, answer, m_last, ent_last = collect_features_gemma(
            model, tok, item["question"],
            checkpoint_layers=ckp_layers, device=device, dtype=dtype,
        )
        correct = item["answer_key"].lower() in answer.lower()
        all_feats.append(feat)
        records.append({
            "item": item, "feat": feat, "answer": answer,
            "margin_last": m_last, "entropy_last": ent_last, "correct": correct,
        })
        mark = "OK" if correct else "WR"
        if (i + 1) % 10 == 0 or i < 5:
            print(f"  [{i+1:03d}][{mark}] m={m_last:6.2f} e={ent_last:5.2f}"
                  f" -> {answer[:18]}", flush=True)
    print(f"  feature collection: {time.time()-t0:.1f}s", flush=True)

    # -------------------------------------------------- quartile bucketing
    sorted_idx = sorted(range(len(records)), key=lambda i: records[i]["margin_last"])
    n = len(records)
    q_labels = ["D", "C", "B", "A"]
    bucket_map = {}
    for rank, idx in enumerate(sorted_idx):
        bucket_map[idx] = q_labels[min(rank * 4 // n, 3)]
    for i, r in enumerate(records):
        q = bucket_map[i]
        r["quadrant"] = q
        r["gt_text"]  = r["item"]["gt"][q]
    m_vals = sorted(r["margin_last"] for r in records)
    boundaries = [m_vals[n // 4], m_vals[n // 2], m_vals[3 * n // 4]]

    cnt = {q: sum(1 for r in records if r["quadrant"] == q) for q in q_labels}
    print(f"\n  quartile boundaries: D<{boundaries[0]:.2f} | C<{boundaries[1]:.2f} | "
          f"B<{boundaries[2]:.2f} | A>={boundaries[2]:.2f}", flush=True)
    print(f"  distribution: A={cnt['A']} B={cnt['B']} C={cnt['C']} D={cnt['D']}", flush=True)
    for q in ["A", "B", "C", "D"]:
        items = [r for r in records if r["quadrant"] == q]
        if items:
            acc = sum(1 for r in items if r["correct"]) / len(items)
            avg_m = sum(r["margin_last"] for r in items) / len(items)
            print(f"  [{q}] n={len(items):2d}  avg_margin={avg_m:6.2f}  acc={acc*100:4.1f}%",
                  flush=True)

    # ----------------------------- correctness x margin (Cohen's d)
    correct_m = [r["margin_last"] for r in records if r["correct"]]
    wrong_m   = [r["margin_last"] for r in records if not r["correct"]]
    if correct_m and wrong_m:
        mu_c = sum(correct_m) / len(correct_m)
        mu_w = sum(wrong_m) / len(wrong_m)
        var_c = sum((x - mu_c) ** 2 for x in correct_m) / max(len(correct_m) - 1, 1)
        var_w = sum((x - mu_w) ** 2 for x in wrong_m)   / max(len(wrong_m) - 1, 1)
        pooled = ((var_c + var_w) / 2) ** 0.5
        d = (mu_c - mu_w) / max(pooled, 1e-6)
        print(f"\n  margin_last (correct n={len(correct_m)})={mu_c:.3f}  "
              f"(wrong n={len(wrong_m)})={mu_w:.3f}  Cohen's d={d:.3f}", flush=True)

    # ----------------------------- feature normalisation
    d_feat = len(all_feats[0])
    feat_means = [sum(r[j] for r in all_feats) / n for j in range(d_feat)]
    feat_stds  = [max((sum((r[j] - feat_means[j]) ** 2 for r in all_feats) / n) ** 0.5, 1e-6)
                  for j in range(d_feat)]
    norm_feats = [normalize(r["feat"], feat_means, feat_stds) for r in records]

    # ---------------------------------------------------------------- Part 2
    # Precompute input_ids per sample. We will NOT precompute embeddings,
    # because Gemma 4's PLE requires going through input_ids -> embeds in the
    # forward pass; the prefix is injected via a layer-0 forward_pre_hook.
    print("\n[Part 2] Precomputing input_ids per sample ...", flush=True)
    turn_end_str = f"{GEMMA_TURN_END}\n"
    turn_end_ids = tok(turn_end_str, return_tensors="pt",
                       add_special_tokens=False).input_ids.to(device)
    t2_str = (f"{GEMMA_TURN_START}user\n{TURN2_Q}{GEMMA_TURN_END}\n"
              f"{GEMMA_TURN_START}model\n")
    t2_ids_template = tok(t2_str, return_tensors="pt",
                          add_special_tokens=False).input_ids.to(device)

    train_samples = []
    for i, r in enumerate(records):
        t1_text = tok.apply_chat_template(
            [{"role": "user", "content": r["item"]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        t1_ids  = tok(t1_text, return_tensors="pt",
                      add_special_tokens=False).input_ids.to(device)
        ans_ids = tok(r["answer"], return_tensors="pt",
                      add_special_tokens=False).input_ids.to(device)
        gt_ids  = tok(r["gt_text"], return_tensors="pt",
                      add_special_tokens=False).input_ids.to(device)
        train_samples.append({
            "feat_norm": norm_feats[i],
            "t1_full_ids": torch.cat([t1_ids, ans_ids, turn_end_ids], dim=1),
            "t2_ids":      t2_ids_template,
            "gt_ids":      gt_ids,
            "quadrant":    r["quadrant"],
        })

    # ---------------------------------------------------------------- Part 3
    print(f"\n[Part 3] Training AMRSTrace for {args.epochs} epochs ...", flush=True)
    amrs = AMRSTrace(args.n_feat, args.k_prefix, args.hidden_dim).to(device)
    print(f"  parameters: {amrs.param_count():,}", flush=True)
    opt = torch.optim.AdamW(amrs.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    # Shared state used by the layer-0 pre-hook
    inject = {"prefix_embeds": None, "prefix_start": None, "k": args.k_prefix}

    def layer0_pre_hook(module, args_, kwargs_):
        pe = inject["prefix_embeds"]
        ps = inject["prefix_start"]
        k  = inject["k"]
        if pe is None or ps is None:
            return None
        hs = args_[0]
        hs = hs.clone()
        # pe is [K, H]; broadcast over batch dim
        hs[:, ps:ps + k, :] = pe.to(hs.dtype)
        new_args = (hs,) + args_[1:]
        return new_args, kwargs_

    handle = layer0.register_forward_pre_hook(layer0_pre_hook, with_kwargs=True)

    best_loss, best_epoch = float("inf"), 0
    t_train = time.time()
    try:
        for epoch in range(1, args.epochs + 1):
            amrs.train()
            random.shuffle(train_samples)
            epoch_loss = 0.0
            for s in train_samples:
                opt.zero_grad()
                feat_t = torch.tensor(s["feat_norm"], dtype=torch.float32, device=device)
                prefix_embeds = amrs(feat_t)  # [K, H], grad
                # Build full input_ids: t1_full + [PAD]*K + t2 + gt
                t1_full = s["t1_full_ids"]
                t2 = s["t2_ids"]
                gt = s["gt_ids"]
                placeholder = torch.full((1, args.k_prefix), pad_id,
                                         dtype=torch.long, device=device)
                full_ids = torch.cat([t1_full, placeholder, t2, gt], dim=1)
                prefix_start = t1_full.shape[1]
                total = full_ids.shape[1]
                labels = torch.full((1, total), -100, dtype=torch.long, device=device)
                gt_start = prefix_start + args.k_prefix + t2.shape[1]
                labels[0, gt_start:gt_start + gt.shape[1]] = gt[0]

                inject["prefix_embeds"] = prefix_embeds
                inject["prefix_start"]  = prefix_start

                loss = model(input_ids=full_ids, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(amrs.parameters(), 1.0)
                opt.step()
                epoch_loss += loss.item()
            sched.step()
            avg = epoch_loss / len(train_samples)

            if avg < best_loss:
                best_loss, best_epoch = avg, epoch
                torch.save({
                    "amrs":       amrs.state_dict(),
                    "feat_means": feat_means,
                    "feat_stds":  feat_stds,
                    "boundaries": boundaries,
                    "epoch":      epoch,
                    "config": {
                        "n_feat":     args.n_feat,
                        "k_prefix":   args.k_prefix,
                        "hidden_dim": args.hidden_dim,
                        "checkpoint_layers": list(ckp_layers),
                        "model_path": args.model_path,
                        "model_family": "gemma-4-E2B-it",
                    },
                }, os.path.join(args.ckpt_dir, "amrs_trace_best.pt"))

            if epoch % 5 == 0 or epoch == 1:
                elapsed = time.time() - t_train
                eta = elapsed / epoch * (args.epochs - epoch)
                print(f"  Epoch {epoch:3d}/{args.epochs}  loss={avg:.4f}  "
                      f"best={best_loss:.4f}@ep{best_epoch}  "
                      f"elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m",
                      flush=True)
    finally:
        handle.remove()

    print(f"\n[Done] best loss = {best_loss:.4f} @ epoch {best_epoch}  "
          f"total train: {(time.time()-t_train)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
