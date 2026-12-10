# Transformer 主线

配合 `model/model.py` 阅读。代码里的注释只留锚点，推导和实验放在这里。

## 0. 一张图

```text
input_ids [B,T]
  -> Embedding [B,T,D]
  -> Block x L
       x -> RMSNorm -> Attention -> + residual
         -> RMSNorm -> FFN/MoE  -> + residual
  -> final RMSNorm [B,T,D]
  -> lm_head [B,T,V]
  -> loss（训练） / sample（推理）
```

decoder-only 的特点：每个位置只能看见自己和左边；训练时一次前向算所有位置的 next-token loss；推理时用 KV cache 逐 token 续写。

## 1. 形状账本

### 默认配置

| 符号 | 含义 | 默认值 |
|---|---|---:|
| B | batch | 32（训练示例） |
| T | 当前送入的 token 数 | 340（预训练示例） |
| P | 已缓存的历史长度 | 0（prefill） |
| S | 键/值总长度，S=P+T | 340 |
| D | hidden_size | 768 |
| L | num_hidden_layers | 8 |
| Hq | Q 头数 | 8 |
| Hkv | KV 头数 | 4 |
| d | head_dim = D/Hq | 96 |
| I | FFN 中间宽度 | 2432 |
| V | 词表 | 6400 |

### 手算示例

为了能手算，示例取 D=16、L=2、Hq=4、Hkv=2、d=4、I=32、V=6400（词表仍用真实大小，只画形状）。

```text
input_ids [1,3]
  -> embed [1,3,16]
  -> q [1,3,4,4]   k/v [1,3,2,4]
  -> scores [1,4,3,3]
  -> context [1,4,3,4]
  -> out [1,3,16]
  -> logits [1,3,6400]
```

**规则：手算只用示例列；代码默认值只在“默认配置”段落出现。不要把 16 和 768 混在一段里。**

## 2. 配置与维度

配置类只决定形状，不参与计算。最常看的几个：

- `hidden_size`：残差流的宽度 D。
- `num_attention_heads`：Hq；`num_key_value_heads`：Hkv。
- `head_dim`：默认 `D // Hq`；RoPE 的旋转维度、注意力的缩放都用它。
- `intermediate_size`：FFN 的 I，默认 `ceil(pi * D / 64) * 64`。
- `vocab_size`：V；Embedding 和 lm_head 的行数。
- `rope_theta`：RoPE 的基频；默认 1e6。
- `max_position_embeddings`：预计算 RoPE 表的长度。
- `tie_word_embeddings`：Embedding 与 lm_head 是否共享权重。

默认配置下：

```text
Q 投影: D -> Hq*d = 8*96 = 768
K 投影: D -> Hkv*d = 4*96 = 384
V 投影: D -> Hkv*d = 384
O 投影: Hq*d -> D = 768
```

## 3. Embedding 与 weight tying

`embed_tokens` 是 `[V,D]` 的查表：`input_ids [B,T]` 的每个 ID 取一行，得到 `[B,T,D]`。

`lm_head` 是 `[V,D]` 的线性层：`hidden [B,T,D]` 乘权重转置，得到 `[B,T,V]` 的 logits。

当 `tie_word_embeddings=True` 时，两者指向同一块参数：

```text
logits[b,t,:] = W @ h[b,t,:]
W[v,:] 既是 token v 的输入 embedding，也是 v 的输出打分向量
```

好处：省一份 `V*D` 参数；输入/输出语义一致，小模型常用。注意保存/加载时框架要能识别共享关系（`_tied_weights_keys`），否则会存两份或加载错。

## 4. RMSNorm

公式：

```text
y = gamma * x / sqrt(mean(x^2) + eps)
```

- 只沿最后一维求平方均值，不做去均值（LayerNorm 会去均值）。
- `gamma` 是可学习的 `[D]` 缩放，初始化为 1。
- `eps` 防止全零向量除零；默认 1e-6。
- 对整体缩放不变：`x -> 2x` 时，分子和分母同时乘 2，输出不变（严格说 eps>0 时略有差异）。
- 实现里通常把平方/均值转 fp32，避免 bf16 下溢。

为什么用 RMSNorm：比 LayerNorm 少一次均值/偏置，计算更省；在大模型里效果足够好。

## 5. RoPE

### 公式

对第 i 对通道（i=0..d/2-1），位置 p 的旋转角：

```text
theta[p,i] = p * base^(-2i/d)
```

把向量按通道分成两半，成对旋转：

```text
x'[2i]   = x[2i]   * cos(theta) - x[2i+1] * sin(theta)
x'[2i+1] = x[2i]   * sin(theta) + x[2i+1] * cos(theta)
```

代码里用 `rotate_half` 实现：

```text
rotate_half([x0,x1,x2,x3]) = [-x2,-x3,x0,x1]
out = x * cos + rotate_half(x) * sin
```

所以 `cos/sin` 要复制成 `[cos, cos]`，让通道 0 和 2 用同一个角，通道 1 和 3 用同一个角。

### 为什么是相对位置

设 `R_p` 是位置 p 的旋转矩阵。对 q 在 p、k 在 r：

```text
(R_p q)^T (R_r k) = q^T R_p^T R_r k = q^T R_{r-p} k
```

点积只依赖 `r-p`，所以 RoPE 把相对距离编码进了注意力分数。位置 0 的旋转是单位矩阵，不改变 q/k。

### YaRN

长上下文时，低频通道（i 大）的角速度太慢，外推会失真。YaRN 的做法：

- 高频通道（i 小）保持原频率；
- 低频通道降为原来的 `1/factor`；
- 中间用 ramp 线性过渡。

代码里的 `low/high` 由 `beta_fast/beta_slow` 反解；只有 `end > original_max_position_embeddings` 时才调整。

### 手算示例

d=4、base=1e6 时，频率 `[1, 0.001]`，位置 1 的角度 `[1, 0.001]`。cos/sin 复制后是 `[cos1, cos0.001, cos1, cos0.001]`。

对 `x=[1,2,3,4]`：

```text
rotate_half(x) = [-3,-4,1,2]
x' = [1*cos1 + (-3)*sin1,
      2*cos0.001 + (-4)*sin0.001,
      3*cos1 + 1*sin1,
      4*cos0.001 + 2*sin0.001]
```

注意配对是 (0,2)、(1,3)，不是 (0,1)、(2,3)。

## 6. Attention

### 核心四步

```text
Q = x Wq, K = x Wk, V = x Wv
scores = Q K^T / sqrt(d)
scores = scores + mask
A = softmax(scores, dim=-1)
out = A V
```

- 除以 `sqrt(d)`：点积的方差随 d 增长，不缩放会让 softmax 饱和、梯度变小。
- 因果 mask：位置 t 只能看 `<= t` 的键；未来位置加 `-inf`，softmax 后为 0。
- mask 必须在 softmax 前加；softmax 后再乘 0 也能屏蔽，但数值上不如加 `-inf` 稳。

### 多头

把 `[B,T,H*d]` 拆成 `[B,T,H,d]`，转置成 `[B,H,T,d]`，每个头独立做注意力，最后合头 `[B,T,H*d]`，再 `o_proj` 回 D。

不同头可以学不同的关系；合头后再投影，让头之间交互。

### GQA

- MHA：Hq = Hkv，每个 Q 头有自己的 K/V。
- MQA：Hkv=1，所有 Q 头共享一组 K/V。
- GQA：1 < Hkv < Hq，折中。

计算时把每个 KV 头复制 `n_rep = Hq/Hkv` 次，得到 `[B,S,Hq,d]`。**复制的是 K/V，不是 Q。** 省的是 KV cache 的显存和带宽。

### KV cache

prefill：一次送完整 prompt `[B,T]`，算所有位置的 K/V，缓存起来。

decode：每次只送 1 个新 token，K/V 拼到 cache 后面，Q 只和新位置算。

```text
cache: [B,P,Hkv,d] + 新 K [B,1,Hkv,d] -> [B,P+1,Hkv,d]
scores: Q [B,Hq,1,d] @ K^T [B,Hq,d,P+1] -> [B,Hq,1,P+1]
```

复杂度：全量前向 `O(T^2 d)`；带 cache 的单步是 `O(S d)`，但总计算量仍是 `O(T^2 d)`。cache 省的是重复计算，不是把复杂度变成线性。

### padding mask

标准形状 `[B,S]`，1 表示有效键。加到 scores 前要广播成 `[B,1,1,S]`：

```text
scores += (1 - mask[:, None, None, :]) * -1e9
```

当前代码的 `unsqueeze(2)` 会得到 `[B,S,1]`，轴不对；见 `docs/bugs.md` 的 BUG-05。

## 7. FFN / SwiGLU

```text
FFN(x) = W_down ( SiLU(W_gate x) * W_up x )
SiLU(a) = a * sigmoid(a)
```

- 两个升维分支：gate 做门控，up 给数值；逐元素相乘后降维。
- 三个 Linear 都无 bias；I 通常取 `ceil(pi*D/64)*64`。
- 参数量约 `3*D*I`；比两个 Linear 的 ReLU FFN 多一个矩阵，但门控效果更好。
- gate 全 0 时，SiLU(0)=0，整支输出 0（下投影无 bias 时）。

## 8. MoE

每个 token 独立路由：

```text
p = softmax(W_router x)          # [N,E]
topk_w, topk_i = topk(p, k)      # [N,k]
y = sum_{j in topk_i} w_j * FFN_j(x)
```

- 只在训练时算 aux loss，鼓励专家负载均衡：
  `L_aux = coef * E * sum_e(load_e * mean_p_e)`。
- `load_e` 是分到专家 e 的 token 比例；`mean_p_e` 是 router 给 e 的平均概率。
- 当前实现没有 capacity factor、没有专家并行；每个专家只处理分到它的行，用 `index_add` 累加。
- 命名坑：代码里专家列表叫 `exports`，`get_model_params` 却按 `mlp.experts` 统计，导致 active 参数估算失真（BUG-06）。

## 9. Block 与 pre-norm

```text
u = x + Attention(RMSNorm(x))
y = u + FFN(RMSNorm(u))
```

- pre-norm：norm 在子层入口，残差是恒等路径。梯度可以从最后一层直接流回第一层，深层更稳。
- post-norm：norm 在残差相加之后（原版 Transformer），深层需要 warmup 和更仔细的初始化。
- 两个子层都保持 `[B,T,D]`，所以残差能直接相加。
- 如果两个子层都输出 0，block 输出就是输入 x。

## 10. Causal LM loss

模型输出 `logits [B,T,V]`，标签 `labels [B,T]`。位置 t 的 logits 预测 `labels[t+1]`：

```text
x = logits[:, :-1, :]    # [B,T-1,V]
y = labels[:, 1:]        # [B,T-1]
loss = CrossEntropy(x.reshape(-1,V), y.reshape(-1), ignore_index=-100)
```

- 移位方向不能反：读到 `[BOS, 九点, 开]` 时，最后一行的目标是 `馆`。
- `-100` 不是词表 ID，是 `ignore_index`，用于 padding 和不计分的 token。
- 分母是有效目标数；如果整批都是 `-100`，均值没有分母，loss 可能 NaN。
- 训练时总损失是 `loss + aux_loss`；dense 模型 aux_loss 为 0。

## 11. Generate

```text
prefill: 送完整 prompt，得到 cache
loop:
  只送新 token（有 cache 时）
  取最后一个位置的 logits
  temperature -> repetition_penalty -> top-k -> top-p
  采样或 argmax
  拼回 input_ids，更新 cache
  遇到 EOS 或达到 max_new_tokens 停止
```

- temperature：`softmax(logits / T)`；T 越小越确定，T 越大越随机。
- top-k：保留分数最高的 k 个，其余置 `-inf`；k 不能大于 V。
- top-p：按概率降序累计，保留累计概率刚超过 p 的最小集合；实现时要保留“首次越过”的那一项。
- repetition_penalty：对已出现的 token 调低分数；正分除 r，负分乘 r。
- batch 生成时每行独立维护 `finished`；已结束的行继续填 EOS，避免打乱 batch 对齐。

当前实现有几个 bug（past_len、top-p、返回值），见 `docs/bugs.md` 的 BUG-11/14/15。

## 12. 常见误区

1. **RoPE 是旋转，不是相加。** 不是 `x + position_embedding`。
2. **RoPE 只作用于 Q/K，不作用于 V。**
3. **GQA 复制的是 K/V，不是 Q。**
4. **mask 要在 softmax 前加 `-inf`。**
5. **loss 的移位方向：`logits[:-1]` 对 `labels[1:]`。**
6. **`view` 不会自动处理非连续张量；转置后要 `contiguous` 或 `reshape`。**
7. **cache 里存的是已经过 RoPE 的 K，不是原始 K。**
8. **`head_dim` 不一定等于 `D//Hq`；RoPE 表要用 `config.head_dim`。**
9. **dropout 在 eval 下关闭；训练/推理结果不同是正常的。**
10. **`-100` 不是 token；它只影响 loss。**
11. **weight tying 需要框架识别共享关系，否则保存/加载会出问题。**
12. **KV cache 省重复计算，不改变 `O(T^2)` 的总计算量。**

## 13. 实验清单

每做一个，先写预测，再跑，再记差异。

| 实验 | 改什么 | 预期 |
|---|---|---|
| RoPE 消融 | 关闭 RoPE | 位置泛化变差；训练 loss 可能仍降 |
| GQA | Hkv=Hq / Hkv=1 | 参数量和 cache 变小；效果看任务 |
| mask 位置 | softmax 前 vs 后 | 前更稳；后可能数值溢出 |
| 残差 | 去掉残差 | 深层难训，loss 降不下去 |
| norm | pre-norm vs post-norm | pre-norm 深层更稳 |
| FFN | SwiGLU vs ReLU | 参数量/效果对比 |
| MoE | aux coef=0 vs 5e-4 | 负载更均衡；主 loss 可能略升 |
| 采样 | temperature/top-k/top-p | 多样性与重复度的权衡 |
| cache | 开/关 | 输出应一致；速度差明显 |
| tying | 开/关 | 参数量差 V*D；小模型通常开 |
