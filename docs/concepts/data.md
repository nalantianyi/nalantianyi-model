# 数据与 Label Mask

配合 `dataset/lm_dataset.py` 阅读。这里只讲“数据怎样变成 loss”，模型结构见 `transformer.md`。

## 1. 三个 mask 别混

| 名称 | 作用 | 典型形状 | 在哪里用 |
|---|---|---|---|
| causal mask | 防止看到未来 token | `[T,T]` 或广播 | `Attention.forward` |
| padding mask | 防止注意力读到 PAD | `[B,S]` -> `[B,1,1,S]` | `Attention.forward` 的 `attention_mask` |
| loss mask | 决定哪些目标计分 | `[B,L]` 或 `[B,L-1]` | `labels=-100` 或 DPO 的 0/1 mask |

关键区别：

- causal mask 管“能不能看”；
- padding mask 管“哪些键有效”；
- loss mask 管“哪些目标算分”。

SFT 中被 mask 掉的 user token 仍然留在 `input_ids` 里，模型能看见它们；只是不作为监督目标。

## 2. Pretrain

一条记录：

```json
{"text": "九点开馆。"}
```

流程：

```text
text
  -> tokenizer(add_special_tokens=False, max_length=L-2, truncation=True)
  -> [正文 tokens]
  -> [BOS] + 正文 + [EOS]
  -> 右侧补 PAD 到 L
  -> input_ids [L]
  -> labels = input_ids.clone()
  -> labels[labels == PAD] = -100
```

以 L=6、正文 [41,52,63] 为例：

```text
input_ids = [1, 41, 52, 63, 2, 0]
labels    = [1, 41, 52, 63, 2, -100]
```

模型 forward 再移位：

```text
logits[:, :-1] 对 labels[:, 1:]
有效目标 = [41, 52, 63, 2]
```

为什么正文最多 L-2：给 BOS 和 EOS 各留一位。即使正文被截断，EOS 仍然存在。

## 3. SFT

一条记录：

```json
{"conversations": [
  {"role": "user", "content": "几点开馆？"},
  {"role": "assistant", "content": "九点开馆"}
]}
```

流程：

```text
messages
  -> apply_chat_template(tokenize=False)  # 字符串
  -> tokenizer -> input_ids [L]
  -> 右侧补 PAD
  -> generate_labels: 只保留 assistant 正文 + EOS
```

目标：只监督 assistant 的回答，不监督 user 的问题。user token 仍在上下文里，帮助模型理解问题。

### label 扫描

1. 初始化 `labels = [-100] * L`。
2. 在 `input_ids` 中找 assistant 头（例如 `<|im_start|>assistant\n` 的 ID）。
3. 找到头之后，`start = i + len(bos_id)`，从回答正文开始。
4. 向后找消息尾（例如 `<|im_end|>\n` 的 ID），`end` 指向它的开头。
5. 把 `[start, end+len(eos_id))` 的 labels 填成对应 input_ids。
6. 从 `end+len(eos_id)` 继续找下一轮。

常见错误：

- `start = i = len(bos_id)`：把起点和扫描指针都设错，导致标签从 user 段开始；
- 上界用 `len(input_ids)` 而不是 `len(eos_id)`：把 PAD 或后续轮次也算进当前回答；
- 截断把 assistant 头切掉：整条样本没有有效目标，整批可能 loss=NaN。

### 形状

```text
input_ids [L]
labels    [L]
model: logits [B,L,V] -> logits[:, :-1] [B,L-1,V]
       labels[:, 1:] [B,L-1]
```

## 4. DPO

一条记录：

```json
{"chosen": [...], "rejected": [...]}
```

两侧是完整对话（问题相同，回答不同）。流程：

```text
chosen/rejected
  -> 各自渲染、分词、补齐到 L
  -> x = ids[:-1]      [L-1]
  -> y = ids[1:]       [L-1]
  -> mask = loss_mask[1:]  [L-1]
```

序列分数：

```text
s = sum_t mask[t] * log_softmax(logits[t])[y[t]]
```

DPO loss：

```text
delta = (s_theta(chosen) - s_theta(rejected))
      - (s_ref(chosen) - s_ref(rejected))
loss = -log sigmoid(beta * delta)
```

- `beta` 控制偏好强度；越大越接近“只学偏好”，越小越接近 SFT。
- `s_ref` 来自冻结的参考模型；没有参考模型就不是 DPO。
- mask 必须和 y 同步切，否则第一个回答 token 会对到错误位置。

## 5. RLAIF / Agent RL

这两类数据集只提供 prompt（和可选的工具、gt），回答由 rollout 生成：

- `RLAIFDataset`：返回 `{"prompt", "answer": ""}`；thinking 开关控制模板是否留 think 块。
- `AgentRLDataset`：返回 `{"messages", "tools", "gt"}`；rollout 负责工具交互，gt 用于评分。

它们不直接产生 loss 张量；采样、评分、更新在 trainer/rollout engine 里。

## 6. 自检清单

- [ ] 用真实 tokenizer 打印一条样本的 `input_ids` 和 `labels`。
- [ ] 确认 user token 的 label 是 `-100`。
- [ ] 确认 assistant 正文和 EOS 有 label。
- [ ] 确认 PAD 的 label 是 `-100`。
- [ ] 构造超长样本，确认截断后至少保留一个 assistant 头。
- [ ] 构造两轮对话，确认第二轮标签没有被第一轮的上界污染。
- [ ] 对 DPO，确认 chosen/rejected 的 mask 与 y 对齐。
