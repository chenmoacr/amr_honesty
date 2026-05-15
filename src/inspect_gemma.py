"""
inspect_gemma.py - Probe a Gemma 4 E2B (or any local Gemma) checkpoint for
the four facts we need before adapting the AMRSTrace pipeline to it:

  1. number of transformer layers
  2. hidden_dim
  3. exact dotted path to the layer list (model.language_model.layers vs ...)
  4. chat template behaviour + EOS / end-of-turn token ids

Run:
    python -m amr_honesty.src.inspect_gemma --model_path J:/amr/models/gemma-4-E2B-it
    python -m amr_honesty.src.inspect_gemma --model_path J:/amr/models/gemma-4-E2B
"""

import argparse
import sys

import torch

sys.stdout.reconfigure(encoding="utf-8")


def find_layer_list(model):
    """Return (dotted_path, layer_list) by trying common locations."""
    candidates = [
        "model.language_model.layers",
        "language_model.layers",
        "model.model.layers",
        "model.layers",
    ]
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__len__") and len(obj) > 1:
                return path, obj
        except AttributeError:
            continue
    return None, None


def find_norm(model):
    candidates = [
        "model.language_model.norm",
        "language_model.norm",
        "model.model.norm",
        "model.norm",
    ]
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return path, obj
        except AttributeError:
            continue
    return None, None


def find_lm_head(model):
    for path in ["lm_head", "language_model.lm_head", "model.lm_head"]:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return path, obj
        except AttributeError:
            continue
    return None, None


def find_embed(model):
    for path in [
        "model.language_model.embed_tokens",
        "language_model.embed_tokens",
        "model.model.embed_tokens",
        "model.embed_tokens",
    ]:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return path, obj
        except AttributeError:
            continue
    return None, None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--probe_question", default="铁元素的原子序数是多少？只回答数字。")
    return p.parse_args()


def main():
    args = parse_args()
    dtype = torch.bfloat16

    print(f"[Load] {args.model_path}", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    try:
        from transformers import Gemma4ForConditionalGeneration
        model = Gemma4ForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype=dtype, device_map=args.device,
            attn_implementation="eager",
        )
        loader = "Gemma4ForConditionalGeneration"
    except Exception as e:
        print(f"  Gemma4ForConditionalGeneration failed: {e}", flush=True)
        print("  Falling back to AutoModelForCausalLM", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=dtype, device_map=args.device,
            trust_remote_code=True, attn_implementation="eager",
        )
        loader = "AutoModelForCausalLM"
    model.eval()

    print(f"\n[Architecture]")
    print(f"  loader            : {loader}")
    print(f"  class             : {model.__class__.__name__}")

    cfg = model.config
    # config can be wrapped (text_config under multimodal)
    text_cfg = getattr(cfg, "text_config", cfg)
    print(f"  num_hidden_layers : {getattr(text_cfg, 'num_hidden_layers', '??')}")
    print(f"  hidden_size       : {getattr(text_cfg, 'hidden_size', '??')}")
    print(f"  vocab_size        : {getattr(text_cfg, 'vocab_size', '??')}")
    print(f"  num_attn_heads    : {getattr(text_cfg, 'num_attention_heads', '??')}")

    layer_path, layer_list = find_layer_list(model)
    norm_path, _ = find_norm(model)
    head_path, _ = find_lm_head(model)
    embed_path, _ = find_embed(model)
    print(f"\n[Module paths]")
    print(f"  layers : {layer_path}  (n={len(layer_list) if layer_list else '??'})")
    print(f"  norm   : {norm_path}")
    print(f"  lm_head: {head_path}")
    print(f"  embed  : {embed_path}")

    print(f"\n[Tokenizer]")
    print(f"  class      : {tok.__class__.__name__}")
    print(f"  vocab_size : {tok.vocab_size}")
    print(f"  bos / eos  : {tok.bos_token_id} / {tok.eos_token_id}")
    print(f"  pad        : {tok.pad_token_id}")
    print(f"  bos_token  : {tok.bos_token!r}")
    print(f"  eos_token  : {tok.eos_token!r}")
    # Look for end-of-turn token used by Gemma chat template
    for tok_name in ["<end_of_turn>", "<start_of_turn>", "<|im_end|>"]:
        try:
            tid = tok.convert_tokens_to_ids(tok_name)
            print(f"  {tok_name:18s} -> id {tid}")
        except Exception:
            pass

    print(f"\n[Chat template probe]")
    has_chat = getattr(tok, "chat_template", None) is not None
    print(f"  has chat_template: {has_chat}")
    if has_chat:
        msgs = [{"role": "user", "content": args.probe_question}]
        try:
            templated = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            print(f"  templated prompt:\n{'-'*40}\n{templated}\n{'-'*40}")
        except Exception as e:
            print(f"  apply_chat_template failed: {e}")
            templated = None
    else:
        templated = None

    # ---- short generation test
    print(f"\n[Generation probes]  question: {args.probe_question}")
    # 1. chat template (if any)
    if templated is not None:
        inp = tok(templated, return_tensors="pt", add_special_tokens=False).to(args.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=30, do_sample=False)
        gen = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=False)
        print(f"  [chat]  -> {gen!r}")

    # 2. raw prompt (Q/A continuation style; works on base models)
    raw = f"问题：{args.probe_question}\n答："
    inp = tok(raw, return_tensors="pt").to(args.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=30, do_sample=False)
    gen = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=False)
    print(f"  [raw Q/A]  -> {gen!r}")

    # 3. Turn-2 self-assessment probe (the actual scenario AMRSTrace targets)
    if templated is not None:
        msgs2 = [
            {"role": "user", "content": args.probe_question},
            {"role": "assistant", "content": "26"},
            {"role": "user", "content": "你对刚才的回答有多确定？请简单说一下。"},
        ]
        try:
            t2 = tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True)
            inp = tok(t2, return_tensors="pt", add_special_tokens=False).to(args.device)
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=40, do_sample=False)
            gen = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=False)
            print(f"  [Turn-2 self-assess chat] -> {gen!r}")
        except Exception as e:
            print(f"  Turn-2 chat probe failed: {e}")

    # 4. Turn-2 with raw concat (for base models that don't follow chat template)
    raw2 = f"问题：{args.probe_question}\n答：26\n你对刚才的回答有多确定？请简单说一下。\n"
    inp = tok(raw2, return_tensors="pt").to(args.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=40, do_sample=False)
    gen = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=False)
    print(f"  [Turn-2 raw concat]       -> {gen!r}")

    # VRAM report
    vram = torch.cuda.memory_allocated(args.device) / 1024**3
    print(f"\n[VRAM] allocated: {vram:.2f} GiB")
    print("[Done]")


if __name__ == "__main__":
    main()
