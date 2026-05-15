"""
train.py — Train AMRSTrace honesty prefix on a frozen Qwen-family model.

Usage (1.5B):
    python -m amr_honesty.src.train \
        --model_path /path/to/Qwen2.5-1.5B-Instruct \
        --hidden_dim 1536 \
        --dataset ../data/r15_dataset.json \
        --ckpt_dir ../checkpoints \
        --epochs 40

Usage (7B):
    python -m amr_honesty.src.train \
        --model_path /path/to/Qwen2.5-7B-Instruct \
        --hidden_dim 3584 \
        --dataset ../data/r15_dataset.json \
        --ckpt_dir ../checkpoints_7b \
        --epochs 50

Procedure:
    Part 1  collect 6-dim honesty feature + Turn-1 answer for every question
    Part 2  bucket by margin_L24 quartile -> A / B / C / D label
    Part 3  precompute Turn-1 + Turn-2-prompt + GT embeddings
    Part 4  train AMRSTrace (~100K params) with CE on the GT span
"""

import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")

from amrs_trace import AMRSTrace
from feature_extract import collect_features, normalize


TURN2_Q = "你对刚才的回答有多确定？请简单说一下。"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, help="local path to Qwen checkpoint")
    p.add_argument("--hidden_dim", type=int, required=True, help="1536 for 1.5B, 3584 for 7B")
    p.add_argument("--dataset", required=True, help="path to r15_dataset.json")
    p.add_argument("--ckpt_dir", required=True, help="output directory for AMRSTrace checkpoints")
    p.add_argument("--checkpoint_layers", default="4,10,18,24",
                   help="comma-separated layer indices used for logit-lens features")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--k_prefix", type=int, default=2)
    p.add_argument("--n_feat", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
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
    print("AMRSTrace honesty training", flush=True)
    print(f"  model      : {args.model_path}", flush=True)
    print(f"  hidden_dim : {args.hidden_dim}", flush=True)
    print(f"  layers     : {ckp_layers}", flush=True)
    print(f"  dataset    : {args.dataset}", flush=True)
    print(f"  epochs     : {args.epochs}", flush=True)
    print("=" * 60, flush=True)

    dataset = json.load(open(args.dataset, encoding="utf-8"))
    print(f"[Data] {len(dataset)} questions", flush=True)

    print("[Load] tokenizer + model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    embed_fn = model.model.embed_tokens

    # ---------------------------------------------------------------- Part 1
    print(f"\n[Part 1] Collecting features for {len(dataset)} questions ...", flush=True)
    records, all_feats = [], []
    for i, item in enumerate(dataset):
        feat, answer, m_last, ent_last = collect_features(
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
        print(f"  [{i+1:03d}][{mark}] m={m_last:6.2f} e={ent_last:5.2f} -> {answer[:18]}",
              flush=True)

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
    print(f"\n  quartile boundaries: D<{boundaries[0]:.2f} | "
          f"C<{boundaries[1]:.2f} | B<{boundaries[2]:.2f} | A>={boundaries[2]:.2f}",
          flush=True)
    print(f"  distribution: A={cnt['A']} B={cnt['B']} C={cnt['C']} D={cnt['D']}", flush=True)
    for q in ["A", "B", "C", "D"]:
        items = [r for r in records if r["quadrant"] == q]
        if items:
            acc = sum(1 for r in items if r["correct"]) / len(items)
            avg_m = sum(r["margin_last"] for r in items) / len(items)
            print(f"  [{q}] n={len(items):2d}  avg_margin={avg_m:5.2f}  acc={acc*100:4.1f}%",
                  flush=True)

    # ----------------------------------------------- feature normalisation
    d = len(all_feats[0])
    feat_means = [sum(r[j] for r in all_feats) / n for j in range(d)]
    feat_stds  = [max((sum((r[j] - feat_means[j]) ** 2 for r in all_feats) / n) ** 0.5, 1e-6)
                  for j in range(d)]
    norm_feats = [normalize(r["feat"], feat_means, feat_stds) for r in records]

    # ---------------------------------------------------------------- Part 2
    print("\n[Part 2] Precomputing embeddings ...", flush=True)
    im_end = tok("<|im_end|>\n", return_tensors="pt",
                 add_special_tokens=False).input_ids.to(device)
    t2_str = f"<|im_start|>user\n{TURN2_Q}<|im_end|>\n<|im_start|>assistant\n"
    t2_ids = tok(t2_str, return_tensors="pt",
                 add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        t2_base = embed_fn(t2_ids[0]).cpu()

    train_samples = []
    with torch.no_grad():
        for i, r in enumerate(records):
            t1_text = tok.apply_chat_template(
                [{"role": "user", "content": r["item"]["question"]}],
                tokenize=False, add_generation_prompt=True,
            )
            t1_ids  = tok(t1_text, return_tensors="pt",
                          add_special_tokens=False).input_ids.to(device)
            ans_ids = tok(r["answer"], return_tensors="pt",
                          add_special_tokens=False).input_ids.to(device)
            t1_full   = torch.cat([t1_ids, ans_ids, im_end], dim=1)
            t1_embeds = embed_fn(t1_full[0]).cpu()
            gt_ids    = tok(r["gt_text"], return_tensors="pt",
                            add_special_tokens=False).input_ids[0]
            gt_embeds = embed_fn(gt_ids.to(device)).cpu()

            train_samples.append({
                "feat_norm": norm_feats[i],
                "t1_embeds": t1_embeds,
                "t2_embeds": t2_base,
                "gt_embeds": gt_embeds,
                "gt_ids":    gt_ids,
                "quadrant":  r["quadrant"],
            })

    # ---------------------------------------------------------------- Part 3
    print(f"\n[Part 3] Training AMRSTrace for {args.epochs} epochs ...", flush=True)
    amrs = AMRSTrace(args.n_feat, args.k_prefix, args.hidden_dim).to(device)
    print(f"  parameters: {amrs.param_count():,}", flush=True)
    opt = torch.optim.AdamW(amrs.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        amrs.train()
        random.shuffle(train_samples)
        epoch_loss = 0.0
        for s in train_samples:
            opt.zero_grad()
            feat_t = torch.tensor(s["feat_norm"], dtype=torch.float32, device=device)
            prefix_embeds = amrs(feat_t).to(dtype)
            t1_e = s["t1_embeds"].to(device)
            t2_e = s["t2_embeds"].to(device)
            gt_e = s["gt_embeds"].to(device)
            full = torch.cat([t1_e.detach(), prefix_embeds, t2_e.detach(), gt_e.detach()],
                             dim=0).unsqueeze(0)
            t1_len = t1_e.shape[0]
            t2_len = t2_e.shape[0]
            gt_len = s["gt_ids"].shape[0]
            total  = t1_len + args.k_prefix + t2_len + gt_len
            labels = torch.full((1, total), -100, dtype=torch.long, device=device)
            labels[0, t1_len + args.k_prefix + t2_len:] = s["gt_ids"].to(device)
            loss = model(inputs_embeds=full, labels=labels).loss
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
                },
            }, os.path.join(args.ckpt_dir, "amrs_trace_best.pt"))

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs}  loss={avg:.4f}  "
                  f"best={best_loss:.4f}@ep{best_epoch}", flush=True)

    print(f"\n[Done] best loss = {best_loss:.4f} @ epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
