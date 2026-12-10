# 阅读指南（旧版）

> 代码已清空注释，本文的“注释约定”已废弃；新入口是 [handbook/00-如何学习](../handbook/00-如何学习.md)。三遍读法仍适用。

这是旧版阅读指南。代码现在没有注释；下面的“注释约定”仅用于理解历史版本，不再适用于当前仓库。三遍读法仍然适用。

## 注释约定

| 标记 | 含义 | 去哪里找 |
|---|---|---|
| `# Q: ... (A-xx)` | 自测题 | `docs/answers.md` |
| `# BUG-xx` | 已知问题，代码保持原样 | `docs/bugs.md` |
| `# DIFF-xx` | 与 MiniMind 的设计差异 | `docs/bugs.md` 的 DIFF 段 |
| `# 详见 docs/concepts/...` | 原理深挖 | `docs/concepts/` |

代码里的注释**不写完整修法**。你按 `docs/bugs.md` 的提示自己改；改完用测试验证。

## 三遍读法

### 第一遍：架构和形状（约 30 分钟）

只看：

- 文件头的数据流和形状账本；
- 每个类的第一行注释；
- 每个方法的输入/输出形状；
- 跳过所有 `BUG`、`Q`、框架细节。

目标：合上文件，能画出

```text
input_ids [B,T]
  -> Embedding [B,T,D]
  -> N x Block
  -> RMSNorm
  -> lm_head [B,T,V]
```

### 第二遍：四条主线（约 2 小时）

按顺序读：

1. `Attention`：QKV、缩放、mask、softmax、合头；
2. `NalantianyiBlock`：pre-norm + 残差；
3. `NalantianyiForCausalLM.forward`：loss 的移位；
4. `generate`：prefill、decode、采样。

每读完一个，去 `docs/concepts/transformer.md` 对一遍公式，再回来读代码。**不要反过来**：先读长文再读代码，容易产生“我懂了”。

### 第三遍：边界和 bug（约 1 小时）

- `docs/bugs.md`：按依赖顺序修；
- `generate` 的 cache、mask、top-p；
- `dataset/lm_dataset.py` 的 label mask；
- `model_lora.py` 的 save/load/merge。

## 文件地图

| 文件 | 先看什么 | 对应概念 |
|---|---|---|
| `model/model.py` | Config -> RMSNorm -> RoPE -> Attention -> Block -> CausalLM | 本目录 `transformer.md` |
| `model/model_lora.py` | LoRA -> apply -> save/load -> merge | `lora.md` |
| `dataset/lm_dataset.py` | PretrainDataset -> SFTDataset -> DPODataset | `transformer.md` 的 loss 段 |
| `trainer/trainer_utils.py` | 先跳过，修语法/导入后再看 | 训练基础设施 |
| `trainer/train_*.py` | 每个文件只看 main 和 train_epoch | 训练循环 |

## 学习循环

每个模块按这个顺序：

1. **预测**：先写下输入/输出形状和关键公式；
2. **实现**：在 `labs/` 从空白写，不复制；
3. **测试**：和 PyTorch/参考实现对比；
4. **对照**：再看 `model/model.py` 的注释；
5. **解释**：用自己的话写 5 行，讲不清的地方回去补。

## 不要做的事

- 不要把注释当规范：注释可能描述“意图”，代码才是事实。
- 不要先看 `# BUG` 再读概念：先建立正确图景，再看偏差。
- 不要一次读完整文件：按三遍读法分层。
- 不要只跑不改：每读一个概念，做一次“改一个变量”的实验。
