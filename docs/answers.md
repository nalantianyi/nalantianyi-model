# 自测答案（旧稿）

> 新的第一课答案是 [handbook/appendices/answers-01.md](../handbook/appendices/answers-01.md)。本文是旧注释版的 A-xx，保留作参考。

先自己写，再对照。答案不只给数字，也说明“为什么”。

## A-01 默认配置里 Q/K/V 各多少通道？

```text
Hq=8, Hkv=4, d=96
Q: Hq*d = 8*96  = 768
K: Hkv*d = 4*96 = 384
V: Hkv*d = 4*96 = 384
```

Q 的宽度等于 hidden_size，是因为 Hq*d 默认等于 D；K/V 只有一半，这是 GQA 省参数/省 cache 的来源。

## A-02 默认 d 和 I 是多少？

```text
d = D // Hq = 768 // 8 = 96
I = ceil(pi * 768 / 64) * 64
  = ceil(2412.74 / 64) * 64
  = ceil(37.7) * 64
  = 38 * 64
  = 2432
```

注意：如果显式传了 `head_dim`，d 不一定等于 `D//Hq`；RoPE 表和投影都要用同一个 d。

## A-03 输入整体乘 2，RMSNorm 输出为什么不变？

```text
y(2x) = gamma * 2x / sqrt(mean((2x)^2) + eps)
      = gamma * 2x / sqrt(4*mean(x^2) + eps)
      = gamma * x / sqrt(mean(x^2) + eps/4)
```

如果 `eps=0`，完全相等；`eps>0` 时分母略小，输出略大一点。所以“尺度不变”是 eps 可忽略时的近似。

这也是 RMSNorm 只控幅度、不控方向的直观含义。

## A-04 位置 0 的旋转角是多少？为什么它不改变 q/k？

```text
theta[0,i] = 0 * base^(-2i/d) = 0
cos(0)=1, sin(0)=0
R_0 = I
```

旋转矩阵是单位矩阵，所以 `R_0 q = q`。位置 0 的 token 不带任何位置偏移。

## A-05 位置 0 的 cos/sin 是多少？

同样是 `cos=1, sin=0`。`rotate_half(x)*0` 为 0，`x*1` 保持原值。

这也解释了为什么代码可以用 `freqs_cos[0,0]` 判断表是否异常：正常应为 1，不是 0。

## A-06 Hq=4、Hkv=2 时，KV cache 是 MHA 的几分之几？

```text
MHA: Hkv=Hq=4，cache 每个位置存 4 个 K 头和 4 个 V 头
GQA: Hkv=2，只存 2 个 K 头和 2 个 V 头
比例 = 2/4 = 1/2
```

K 和 V 各自减半，总 cache 也减半。注意 Q 的头数不变，计算时 K/V 会 repeat 到 4 个头。

## A-07 Hkv=1 时，哪些张量变小？

- `k_proj/v_proj` 的输出宽度：`Hkv*d = d`；
- KV cache：`[B,S,1,d]`，是 MHA 的 `1/Hq`；
- `repeat_kv` 的输入更小，但输出仍是 `[B,S,Hq,d]`；
- Q 投影、注意力分数、输出宽度不变。

这就是 MQA（Multi-Query Attention）。它最省 cache，但可能损失一些表达能力；GQA 是折中。

## A-08 gate 全 0 时，FFN 这一支输出是多少？

```text
SiLU(0) = 0 * sigmoid(0) = 0
SiLU(gate(x)) * up(x) = 0 * up(x) = 0
down_proj(0) = 0（无 bias）
```

所以整支 FFN 输出 0，残差只保留输入。门控全关时，这一层相当于恒等映射。

## A-09 两个子层都输出 0 时，block 输出是什么？

```text
u = x + 0 = x
y = u + 0 = x
```

输出就是输入 x。残差保证“子层什么都不做”时信息不丢；这也是深层能训练的原因之一。

## A-10 r=16、D=768 时，一个方阵投影的 LoRA 参数量？

```text
A: [r, d_in]  = [16,768] -> 12,288
B: [d_out, r] = [768,16] -> 12,288
合计 24,576
```

Q 和 O 各一个，每层 49,152；8 层 393,216 ≈ 0.39M。

对比全量 Q 投影：`768*768 = 589,824`。LoRA 约为其 4.2%。

如果 r 增大到 32，参数量翻倍；如果给 K/V/FFN 也挂，参数量继续增加。
