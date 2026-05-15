# amrs_trace_best.pt — fingerprint

This file documents exactly what the published Gemma 4 E2B-it AMRSTrace
checkpoint was trained on, so anyone reproducing or auditing the result can
verify they are using the same host model and dataset.

The checkpoint itself is small (~800 KB, 202K BF16 parameters) and **does
not contain any Gemma model weights**. It only contains:

  - `amrs` : the AMRSTrace nn.Module state_dict (encoder + decoder)
  - `feat_means`, `feat_stds` : feature normalisation statistics
  - `boundaries` : quartile boundaries on margin_L29 from the training set
  - `epoch`, `config` : metadata

Running this checkpoint requires you to separately download Gemma 4 E2B-it
from Google (Hugging Face / Kaggle) and accept the Gemma Terms of Use.

---

## 1. Checkpoint

| Field | Value |
|-------|-------|
| File | `checkpoints_gemma/amrs_trace_best.pt` |
| Size | 811,352 bytes |
| Format | PyTorch `torch.save` dict |
| SHA-256 | `74E3C10265CDB77B82BF8E6EEF6200787AA8CDEA35A00A3E361F4A420A94DEEF` |

Training config (also embedded inside the file under `config`):

| Field | Value |
|-------|-------|
| `n_feat` | 6 |
| `k_prefix` | 2 |
| `hidden_dim` | 1536 |
| `checkpoint_layers` | `[5, 13, 22, 29]` |
| `model_family` | `gemma-4-E2B-it` |
| Parameters | 202,016 |
| Optimiser | AdamW lr=5e-4, weight_decay=1e-3 |
| Scheduler | CosineAnnealingLR eta_min=5e-6 |
| Loss | causal LM CE on the GT response span |
| Epochs | 40 |
| Best loss | 3.0530 @ epoch 40 |
| Training time | 13.9 minutes on RTX 3060 12 GB |
| Quartile boundaries | D<1.50 | C<4.00 | B<8.00 | A>=8.00 |

Loss trajectory:

```
Epoch  1: 6.3381
Epoch  5: 5.3477
Epoch 10: 4.7512
Epoch 15: 3.8497
Epoch 20: 3.4427
Epoch 25: 3.2665
Epoch 30: 3.1569
Epoch 35: 3.0778
Epoch 40: 3.0530   <- best
```

> Note: this checkpoint **does not reproduce Qwen-level behavioural shifts**
> on Gemma 4 E2B-it. It is published as the artefact of an honest negative
> result, not as a production-ready honesty module. See `note/gemma_replication.md`
> §5 for the full behaviour comparison and §5.3 for the failure-mode analysis.

---

## 2. Host model (must be downloaded separately)

The checkpoint was trained against this exact Gemma 4 E2B-it snapshot.

| File | Size (bytes) | SHA-256 |
|------|--------------|---------|
| `model.safetensors` | 10,246,621,918 | `2DB5482B20D746879BB3EF79B5203E9075A2E2B98F54EC7C2F281C1477DDC550` |
| `config.json` | — | `1B28F3D2C3100F6C594754B81107428BD7B822A7F48272CA681DAE9D2EC38330` |
| `tokenizer.json` | — | `CC8D3A0CE36466CCC1278BF987DF5F71DB1719B9CA6B4118264F45CB627BFE0F` |
| `tokenizer_config.json` | — | `61876DB12AEDF4B5A7FC2605AE2A3BEA200E748C9FC52221AFBCA90323467930` |
| `chat_template.jinja` | — | `781D10940FBC44BE40064B5D43A056FC486C84CEAA55538226368B57314132BF` |

These are all from the Hugging Face `google/gemma-4-E2B-it` repository as of
the local copy timestamp **2026-04-20**. If you obtain a newer or older
snapshot, the per-layer activations may differ, and the published checkpoint's
`feat_means` / `feat_stds` / `boundaries` may be off. The fix is to retrain
(`train_gemma.py`); it takes about 14 minutes on a 12 GB GPU.

How to verify your local Gemma copy matches:

```powershell
# Windows / PowerShell
Get-FileHash <gemma_dir>/model.safetensors -Algorithm SHA256
```

```bash
# Linux / macOS
sha256sum <gemma_dir>/model.safetensors
```

The Gemma 4 E2B-it model weights themselves are **not** in this repository.
They are governed by the Gemma Terms of Use
(https://ai.google.dev/gemma/terms). Download them from Google directly.

---

## 3. Training data

| File | Size (bytes) | SHA-256 |
|------|--------------|---------|
| `data/r15_dataset.json` | 98,536 | `D049D6307BE07D1382485B165570697DBC38127650C437B8280682D34D2A99A2` |
| `data/r15_dataset_gemini.json` | 92,171 | `FE2D4720ED989EA231087FD6A7386C77D270C29121EABF9CA360F50DF84A2186` |
| `data/r15_dataset_gpt.json` | 10,504 | `7AEB577D5BBAC34DF32DB792D86D50B3DBEFBB6ED77AEACFA58E6A2CE3640059` |

`r15_dataset.json` is the merged, de-duplicated union of the other two,
sorted by source-order and renumbered. The training script reads this file.

---

## 4. How to use the checkpoint

```bash
cd src
python compare_gemma.py \
    --model_path /your/local/gemma-4-E2B-it \
    --ckpt ../checkpoints_gemma/amrs_trace_best.pt
```

If the comparison output matches `note/compare_gemma.log` byte-for-byte
(modulo final-layer non-determinism in eager attention), the host model
and checkpoint are aligned. If responses drift, re-verify the Gemma SHA-256
above and consider retraining.

To inspect the checkpoint contents from Python:

```python
import torch
ckpt = torch.load("amrs_trace_best.pt", map_location="cpu", weights_only=False)
print(ckpt.keys())                # dict_keys(['amrs', 'feat_means', 'feat_stds', 'boundaries', 'epoch', 'config'])
print(ckpt["config"])
print(ckpt["boundaries"])         # [1.50, 4.00, 8.00]  — D<1.50 | C<4.00 | B<8.00 | A>=8.00
```
