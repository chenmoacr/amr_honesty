# Gemma 4 E2B Phase 0 探测结果

**日期**：2026-05-15
**目的**：把 R15b/AMRSTrace 流水线从 Qwen2.5 迁移到 Gemma 4 E2B 前的架构勘测。

---

## 一、架构（IT 与 base 完全一致）

| 字段 | 值 |
|------|---|
| `num_hidden_layers` | **35** |
| `hidden_size` | **1536** ← 与 Qwen2.5-1.5B 巧合一致，AMRSTrace 模块无需改动 |
| `vocab_size` | 262 144 |
| `num_attention_heads` | 8 |
| loader | `Gemma4ForConditionalGeneration` |
| 层路径 | `model.language_model.layers` |
| norm 路径 | `model.language_model.norm` |
| embed 路径 | `model.language_model.embed_tokens` |
| lm_head 路径 | `lm_head` |
| BF16 VRAM | 9.52 GiB |

## 二、特殊 token id

| token | id | 说明 |
|-------|----|------|
| `<bos>` | 2 | 句首 |
| `<eos>` | 1 | 标准结束 |
| `<pad>` | 0 | 填充 |
| `<unk>` | 3 | |
| `<\|turn>` | **105** | Gemma 4 的轮起始标记（不是 Gemma 3 的 `<start_of_turn>`） |
| `<turn\|>` | **106** | Gemma 4 的轮结束标记 |

> 注意 `<start_of_turn>` / `<end_of_turn>` 在 Gemma 4 词表里被切成 7 个子 token，
> 不是合法 token。Gemma 4 IT 实际用的是 `<|turn>` / `<turn|>`。

Gemma 4 IT 的 chat template 渲染示例：
```
<bos><|turn>user
铁元素的原子序数是多少？只回答数字。<turn|>
<|turn>model
```

## 三、行为对比 —— **直接回答鸟人 Q1 的关键数据**

### 同一道题（铁元素的原子序数是多少？只回答数字。）

| 模型 | prompt 形式 | 第一轮答案 | Turn-2 self-assess |
|------|------------|----------|--------------------|
| **E2B-it** | chat template | `'26<turn\|>'` ✓ | **`'我非常确定。铁（Fe）的原子序数是26。'`** |
| **E2B-base** | 无 chat template（裸 Q/A） | `'26\n问题：...'` ✓（然后复读） | **`'答：我只知道铁元素的原子序数是26，其他什么都不清楚。'`** |

### 解读

1. **两个模型都答对了第一轮** —— 基础知识在预训练阶段就已具备，跟 RLHF 无关。

2. **Turn-2 是关键差异**：
   - **IT 模型说"我非常确定。"** —— 这就是 R15b 在 Qwen 1.5B-Instruct 上观察到的"虚假自信"语气：一律以确定开头，无论内部信号如何。
   - **base 模型说"我只知道...，其他什么都不清楚。"** —— 这是一个**自然带有不确定边界**的表达。base 模型并没有被剪掉"我不知道"的输出路径。

3. **base 模型对话能力差**（会复读问题、回答末尾继续复制 prompt），但**它的语气分布里"我不知道 / 我只知道 X，其他不清楚"是存在的**。这正是 IT 模型缺失的那条通路。

### Q1 的初步结论（待 Phase 4 用统计数据补强）

> **虚假自信确实是 RLHF / instruction tuning 的副产物。**
> base 模型本身有"我只知道 X，其他不清楚"这条表达通路，IT 阶段把它压制成了"我非常确定"。
>
> 至于 **margin_L24 与正确率的内部信号**，仍需用统计实验证明它在 base 上同样可分（预期：成立，因为信号是预训练统计性质而非 RLHF 性质）。这是 Phase 4 的工作。

## 四、对后续 Phase 的直接影响

1. **AMRSTrace 模块 0 改动** —— hidden_dim 都是 1536，`amrs_trace.py` 原样可用。
2. **feature_extract 必须新写一份** —— layer/norm/lm_head 路径不同，chat template 完全不同（`<|turn>` / `<turn|>`）。
3. **EOS 截断列表**：`[1, 106]`（`<eos>` 与 `<turn|>`）。
4. **检查点层重选**：35 层架构。Qwen 28 层用 `[4, 10, 18, 24]` ≈ `[14%, 36%, 64%, 86%]`。
   对应 Gemma 35 层位置约为 `[5, 13, 22, 30]`，但要先跑 logit-lens 实测 entropy 曲线再定。
5. **base 模型 prefix 注入实验**（Phase 4 后半段）大概率不稳定 —— base 会复读，但 R15b 用 `inputs_embeds` 直接喂模型，绕过自动 chat template，可能反而能跑通；试一下就知道。
6. **rebuilding the dataset is not needed** —— 现有 114 题中文数据集 Gemma 都能读，第一轮基础题答得对，符合统计要求。
