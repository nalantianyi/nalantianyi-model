# LoRA

配合 `model/model_lora.py` 阅读。

## 1. 公式

冻结基座权重 `W [d_out, d_in]`，学习一个低秩增量：

```text
ΔW = s * B A
A: [r, d_in]
B: [d_out, r]
s = alpha / r
```

前向：

```text
y = x W^T + s * (x A^T) B^T
  = x (W + s B A)^T
```

- `r` 是秩，通常 8/16/32；`r << min(d_in, d_out)`。
- `B` 初始化为 0，所以初始 `ΔW=0`，模型输出与基座完全一致。
- `A` 用 `normal(0, 0.02)` 初始化；首步只有 `B` 有非零梯度，`A` 的梯度乘上了零矩阵 `B`。
- `scaling` 是 buffer，不进优化器，但会进 state_dict。

## 2. 参数量

对一个 `[d_out, d_in]` 的投影：

```text
LoRA 参数 = r*d_in + d_out*r = r*(d_in + d_out)
全量参数 = d_out*d_in
```

例：D=768，Q/O 都是 `[768,768]`，r=16：

```text
每个投影: 16*(768+768) = 24,576
Q + O: 49,152 / 层
8 层: 393,216 ≈ 0.39M
```

K/V 是 `[384,768]`，不是方阵；默认的 `apply_lora` 只挑方阵，所以不会给 K/V 挂 LoRA。FFN 的 `[2432,768]` 也不是方阵，默认不挂。要挂更多层，需要按名字显式选。

## 3. 目标层

常见选择：

- 只挂 `q_proj, o_proj`：参数最少，通常够用。
- 挂 `q_proj, k_proj, v_proj, o_proj`：注意力全挂。
- 再挂 `gate_proj, up_proj, down_proj`：容量更大，参数更多。

当前实现按“方阵”筛，等价于只挂 Q/O。这是设计选择，不是 bug；但在 Qwen 等模型上，通常按名字选更可控。

## 4. 初始化

```text
A ~ N(0, 0.02)
B = 0
```

为什么 `B=0`：

- 初始 `ΔW=0`，不破坏基座。
- 首步 `dL/dA` 含 `B`，所以 A 暂时没有梯度；`dL/dB` 含 `A(x)`，B 先更新。
- 下一步 B 非零，A 开始收到梯度。

## 5. 保存与加载

保存的内容：

```text
model.layers.0.self_attn.q_proj.lora.A.weight   [r,d_in]
model.layers.0.self_attn.q_proj.lora.B.weight   [d_out,r]
model.layers.0.self_attn.q_proj.lora.scaling    []
```

加载时：

1. 先用同一基座、同一 rank、同一目标层调用 `apply_lora`；
2. 再按完整键名装入 A/B/scaling；
3. rank 或目标层不一致会形状错误或静默跳过。

当前实现的键名裁剪有 bug（BUG-L2）：`module.` 前缀和 `lora.` 局部键都可能对不上，`strict=False` 会把缺失键静默忽略。

## 6. 合并

```text
W' = W + s * B A
```

合并后推理只用原尺寸投影，没有额外延迟。注意：

- 先确保 `load_lora` 成功；如果 B 还是 0，merge 等于没加。
- 合并通常在 fp32 做，再转 fp16 保存，减少舍入误差。
- 合并后的权重是普通 state_dict，不再需要 LoRA 代码。

## 7. 当前代码的 bug

| ID | 位置 | 现象 | 提示 |
|---|---|---|---|
| BUG-L1 | `LoRA.forword` | 方法名拼错，`nn.Module` 调用 `forward` 时报 `NotImplementedError` | 改成 `forward` |
| BUG-L2 | `load_lora` / `save_lora` | `module.` 前缀裁剪错误；局部键多出 `lora.` | 先去掉 `module.`，再去掉 `{name}.lora.` |
| BUG-L3 | `save_lora` | `.float` 少了 `()`，保存的是绑定方法 | 改成 `.float()` |
| BUG-L4 | `apply_lora` | r 等于层宽度时，新挂的 A/B 也是方阵，可能被递归选中 | 先收集目标层，再挂；或按名字选 |

## 8. 实验

1. **rank 消融**：r=4/8/16/32，看可训练参数、loss、生成质量。
2. **目标层消融**：只 Q/O vs 注意力全挂 vs 再加 FFN。
3. **初始化**：B=0 vs 随机小值；观察首步梯度。
4. **merge 等价**：merge 前后同一输入输出误差应 < 1e-3（fp16 下）。
5. **DDP/compile 前缀**：模拟 `module.` 和 `_orig_mod.`，验证 save/load。
