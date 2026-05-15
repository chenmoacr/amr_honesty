"""Quick: find the actual token ids for Gemma 4's turn markers."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("J:/amr/models/gemma-4-E2B-it")

for s in ["<|turn>", "<turn|>", "<bos>", "<eos>", "<pad>",
          "<start_of_turn>", "<end_of_turn>", "<unk>"]:
    ids = tok(s, add_special_tokens=False).input_ids
    decoded = [tok.decode([i]) for i in ids]
    print(f"  {s!r:25s} -> ids={ids}  decoded={decoded}")

# Also: how does the chat template actually tokenise end of model turn?
msgs = [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}]
templated = tok.apply_chat_template(msgs, tokenize=False)
print(f"\n  full template:\n{templated!r}")
ids = tok(templated, add_special_tokens=False).input_ids
# Walk ids and find special-ish ones
print(f"  ids: {ids}")
for i in ids:
    s = tok.decode([i])
    if any(c in s for c in "<|>"):
        print(f"    id {i:6d} -> {s!r}")
