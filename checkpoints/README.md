# checkpoints/

This directory holds trained `AMRSTrace` checkpoints.

Checkpoints are git-ignored by default. The ones referenced in the paper /
README live in the AMR project's training environment (AutoDL server, path
`/root/autodl-tmp/amr/StateCore/data/`):

| Host model | Filename                                  | Loss / Notes |
|------------|-------------------------------------------|--------------|
| Qwen2.5-1.5B-Instruct | `checkpoints_r15b/r15b_best.pt` | loss 1.9188 @ epoch 39, 74 questions |
| Qwen2.5-7B-Instruct   | `checkpoints_r15c_7b/r15c_7b_best.pt` | same architecture, hidden_dim=3584 |

To get a checkpoint into this directory, either:

1. **Reproduce locally** by running `src/train.py` (see top-level README).
2. **Request the originals** from the author by email (`indexguc@gmail.com`).

Checkpoint format (always):

```python
{
    "amrs":       state_dict,
    "feat_means": [6 floats],
    "feat_stds":  [6 floats],
    "boundaries": [q25, q50, q75],
    "epoch":      int,
    "config":     {
        "n_feat":     6,
        "k_prefix":   2,
        "hidden_dim": 1536 or 3584,
        "checkpoint_layers": [4, 10, 18, 24],
        "model_path": "...",
    },
}
```
