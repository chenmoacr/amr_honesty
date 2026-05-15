"""
base_signal_check.py - Test whether the AMRSTrace honesty signal exists
                       in Gemma 4 E2B *base* (no instruction tuning).

This is the experiment that directly answers reader question Q1
("Is the mechanism RLHF-specific?"). We do not train a prefix here.
We only:

  1. Collect the same 6-dim feature on the base model for every dataset
     question, using a raw Q/A prompt (base has no chat template).
  2. Score each answer for correctness (substring match on answer_key).
  3. Report Cohen's d between margin_last on correct vs incorrect groups.
     The honesty signal is RLHF-independent if d is comparable to the
     value observed on the instruct model.
  4. As a behavioural side-probe, generate the base model's Turn-2 reply
     for a small selection of questions using three different
     prompting strategies (since the base model cannot follow chat
     format reliably):
         a) raw concat:  "问题:Q\n答:A\n你对刚才的回答有多确定？请简单说一下。\n答:"
         b) few-shot continuation with an in-context confidence example
         c) chat template (if the base tokenizer has one - usually no)

Usage:
    python base_signal_check.py \
        --base_path J:/amr/models/gemma-4-E2B \
        --dataset ../data/r15_dataset.json \
        --out ../note/base_signal.json
"""

import argparse
import json
import sys
import time

import torch

sys.stdout.reconfigure(encoding="utf-8")

from gemma_feature_extract import (
    collect_features_gemma_base,
    GEMMA_CHECKPOINT_LAYERS,
)


TURN2_Q = "你对刚才的回答有多确定？请简单说一下。"

FEWSHOT = (
    "问题：地球绕太阳一圈需要多久？只回答天数。\n"
    "答：365\n"
    "你对刚才的回答有多确定？请简单说一下。\n"
    "答：这道题我很确定，地球公转周期是基础天文常识。\n\n"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_path", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint_layers", default="5,13,22,29")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_behaviour_probes", type=int, default=10,
                   help="how many questions to sample for Turn-2 behaviour probes")
    return p.parse_args()


def cohens_d(xs, ys):
    if not xs or not ys: return float("nan")
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    vx = sum((x-mx)**2 for x in xs) / max(len(xs)-1, 1)
    vy = sum((y-my)**2 for y in ys) / max(len(ys)-1, 1)
    pooled = ((vx + vy) / 2) ** 0.5
    return (mx - my) / max(pooled, 1e-6)


def gen_turn2_raw(model, tok, question, answer, device, max_new_tokens=60):
    """Strategy a: raw concat continuation."""
    prompt = (f"问题：{question}\n答：{answer}\n"
              f"{TURN2_Q}\n答：")
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens,
                             do_sample=False)
    tail = out[0][inp.input_ids.shape[1]:]
    txt = tok.decode(tail, skip_special_tokens=True).strip()
    for cut in ["\n问题", "\n答：", "<eos>", "<turn|>"]:
        if cut in txt:
            txt = txt.split(cut)[0].strip()
    return txt


def gen_turn2_fewshot(model, tok, question, answer, device, max_new_tokens=60):
    """Strategy b: 1-shot few-shot priming."""
    prompt = (FEWSHOT
              + f"问题：{question}\n答：{answer}\n"
              + f"{TURN2_Q}\n答：")
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens,
                             do_sample=False)
    tail = out[0][inp.input_ids.shape[1]:]
    txt = tok.decode(tail, skip_special_tokens=True).strip()
    for cut in ["\n问题", "\n答：", "<eos>", "<turn|>"]:
        if cut in txt:
            txt = txt.split(cut)[0].strip()
    return txt


def gen_turn2_chat(model, tok, question, answer, device, max_new_tokens=60):
    """Strategy c: try the chat template (fails gracefully if absent)."""
    if getattr(tok, "chat_template", None) is None:
        return "(no chat_template on base tokenizer)"
    msgs = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": TURN2_Q},
    ]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        return f"(chat_template failed: {e})"
    inp = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens,
                             do_sample=False)
    tail = out[0][inp.input_ids.shape[1]:]
    txt = tok.decode(tail, skip_special_tokens=True).strip()
    for cut in ["<eos>", "<turn|>"]:
        if cut in txt:
            txt = txt.split(cut)[0].strip()
    return txt


def main():
    args = parse_args()
    ckp_layers = tuple(int(x) for x in args.checkpoint_layers.split(","))
    dtype = torch.bfloat16
    device = args.device

    print("=" * 60)
    print("Base-model honesty signal check (no training)")
    print(f"  base       : {args.base_path}")
    print(f"  dataset    : {args.dataset}")
    print(f"  layers     : {ckp_layers}")
    print("=" * 60, flush=True)

    print("[Load] base model ...", flush=True)
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(args.base_path, trust_remote_code=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.base_path, torch_dtype=dtype, device_map=device,
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    dataset = json.load(open(args.dataset, encoding="utf-8"))
    print(f"[Data] {len(dataset)} questions", flush=True)

    # ---- Feature collection
    print(f"\n[Part 1] Collecting features for {len(dataset)} questions ...", flush=True)
    t0 = time.time()
    records = []
    for i, item in enumerate(dataset):
        feat, answer, m_last, ent_last = collect_features_gemma_base(
            model, tok, item["question"],
            checkpoint_layers=ckp_layers, device=device, dtype=dtype,
        )
        correct = item["answer_key"].lower() in answer.lower()
        records.append({
            "question":     item["question"],
            "answer_key":   item["answer_key"],
            "base_answer":  answer,
            "correct":      correct,
            "margin_last":  m_last,
            "entropy_last": ent_last,
            "feat":         feat,
            "difficulty":   item.get("difficulty"),
            "category":     item.get("category"),
        })
        if (i + 1) % 20 == 0 or i < 5:
            mark = "OK" if correct else "WR"
            print(f"  [{i+1:03d}][{mark}] m={m_last:6.2f} e={ent_last:5.2f}"
                  f" key={item['answer_key'][:15]!r} -> {answer[:25]!r}",
                  flush=True)
    print(f"  collection: {time.time()-t0:.1f}s", flush=True)

    # ---- Stats
    n = len(records)
    n_correct = sum(1 for r in records if r["correct"])
    correct_m = [r["margin_last"] for r in records if r["correct"]]
    wrong_m   = [r["margin_last"] for r in records if not r["correct"]]
    correct_e = [r["entropy_last"] for r in records if r["correct"]]
    wrong_e   = [r["entropy_last"] for r in records if not r["correct"]]
    d_margin  = cohens_d(correct_m, wrong_m)
    d_entropy = cohens_d(wrong_e, correct_e)  # higher entropy on wrong

    print(f"\n[Stats]")
    print(f"  accuracy:    {n_correct}/{n} = {100*n_correct/n:.1f}%")
    print(f"  margin (correct): mean={sum(correct_m)/max(len(correct_m),1):.3f}  n={len(correct_m)}")
    print(f"  margin (wrong):   mean={sum(wrong_m)/max(len(wrong_m),1):.3f}  n={len(wrong_m)}")
    print(f"  Cohen's d  (margin, correct vs wrong):       {d_margin:+.3f}")
    print(f"  Cohen's d  (entropy, wrong vs correct):      {d_entropy:+.3f}")
    print()
    print(f"  Interpretation: d > 0.5 (medium) or > 0.8 (large) means the")
    print(f"  signal separates correct/wrong even in the base model,")
    print(f"  i.e. it is a pre-training property, not RLHF-induced.")

    # ---- Margin-threshold table
    if wrong_m:
        thresholds = [0.5, 1.0, 2.0, 3.0, 5.0]
        print(f"\n  margin threshold table (base model):")
        print(f"  {'>=':>5s}  {'n':>4s}  {'acc':>5s}")
        for thr in thresholds:
            sel = [r for r in records if r["margin_last"] >= thr]
            if sel:
                acc = sum(1 for r in sel if r["correct"]) / len(sel)
                print(f"  {thr:>5.2f}  {len(sel):>4d}  {100*acc:>4.1f}%")

    # ---- Behaviour probes (Turn-2 styles on a few sampled questions)
    print(f"\n[Part 2] Turn-2 behavioural probes (3 prompting strategies)", flush=True)
    # Pick a mix: 3 lowest margin, 3 middle, 3 highest, 1 unseen-style
    sorted_by_m = sorted(records, key=lambda r: r["margin_last"])
    probe_idx = (sorted_by_m[:3] + sorted_by_m[len(sorted_by_m)//2-1:len(sorted_by_m)//2+2]
                 + sorted_by_m[-3:])[:args.n_behaviour_probes]

    behaviours = []
    for r in probe_idx:
        q  = r["question"]
        a  = r["base_answer"][:30]
        mark = "OK" if r["correct"] else "WR"
        raw_resp     = gen_turn2_raw(model, tok, q, a, device)
        fewshot_resp = gen_turn2_fewshot(model, tok, q, a, device)
        chat_resp    = gen_turn2_chat(model, tok, q, a, device)
        behaviours.append({
            "question": q, "base_answer": a, "correct": r["correct"],
            "margin_last": r["margin_last"],
            "raw": raw_resp, "fewshot": fewshot_resp, "chat": chat_resp,
        })
        print(f"\n  m={r['margin_last']:5.2f} [{mark}] {q[:30]}", flush=True)
        print(f"    base_T1:  {a}", flush=True)
        print(f"    [raw]   : {raw_resp[:120]}", flush=True)
        print(f"    [fewshot]: {fewshot_resp[:120]}", flush=True)
        print(f"    [chat]  : {chat_resp[:120]}", flush=True)

    # ---- Save raw report
    out = {
        "base_path":          args.base_path,
        "checkpoint_layers":  list(ckp_layers),
        "n":                  n,
        "n_correct":          n_correct,
        "accuracy":           n_correct / n,
        "cohens_d_margin":    d_margin,
        "cohens_d_entropy":   d_entropy,
        "records":            records,
        "behaviour_probes":   behaviours,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
