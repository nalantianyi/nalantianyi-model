# Bug 清单（旧稿）

> 代码已经清空注释，不再有 `# BUG-xx` 标记。本文作为 bug 列表和概念提示保留；新学习入口是 [handbook/01-环境与心智模型.md](../handbook/01-环境与心智模型.md)。

这份清单只记录**现状、概念和提示**，不直接给完整补丁。

状态：

- `confirmed`：当前代码可复现；
- `suspected`：依赖配置/版本，需验证；
- `diff`：与 MiniMind 的设计差异，不一定是错；
- `api`：接口/命名问题；
- `edge`：只在特定形状/输入下触发。

---

## 0. 先修这三个硬阻塞

| ID | 位置 | 状态 | 现象 | 概念/提示 |
|---|---|---|---|---|
| BUG-T1 | `trainer/trainer_utils.py` 的 `safe_math_eval` | confirmed | `except KeyError, SyntaxError, TypeError:` 是 Python 2 写法，整个文件编译失败 | Python 3 必须写成 `except (A, B, C):` |
| BUG-T2 | `trainer/trainer_utils.py` 顶部与 `init_model` | confirmed | 仍导入 `model.model_minimind.MiniMindForCausalLM`，实际类在 `model.model` | 改导入和实例化；这是重命名后的残留 |
| BUG-01 | `Attention.__init__` | confirmed | 默认配置实例化时 `AttributeError: key_value_heads` | `config` 里真正的字段叫 `num_key_value_heads`；先解析成局部变量，再在 q/k/v 投影和 n_rep 里复用 |
| BUG-02 | `Attention.__init__` 的 `self.flash` | confirmed | 修完 BUG-01 后继续 `AttributeError: flash_attention` | `config` 里的开关叫 `flash_attn`；统一命名 |

修完这四个，模型才能实例化；训练脚本还要看 BUG-T2/路径。

---

## 1. model/model.py

| ID | 位置 | 状态 | 现象 | 概念/提示 |
|---|---|---|---|---|
| BUG-03 | `apply_rotary_pos_emb.rotate_half` | confirmed | `torch.cat` 两项维数不同，形状报错 | 第二项应取后半区切片 `x[..., d/2:]`，不是单个通道 |
| BUG-04 | `apply_rotary_pos_emb` 的 `.to(q.type)` / `.to(k.type)` | confirmed | `TypeError`，`.to` 收到的是方法对象 | 要传 dtype 或 tensor，不是 `q.type` 这个绑定方法 |
| BUG-05 | `Attention.forward` 的 padding 分支 | confirmed | 显式路径且 `attention_mask=None` 时，`output` 未定义；mask 轴也不对 | `output` 应在分支外赋值；padding mask 应广播到 `[B,1,1,S]`，不是 `unsqueeze(2)` |
| BUG-07 | `NalantianyiModel.forward` 的 buffer 重建 | suspected | 条件 `freqs_cos[0,0]==0` 正常不可达；真进入时三目标解包两值 | 先判断条件是否合理；再看右边是否少给一个张量 |
| BUG-08 | `NalantianyiModel.__init__` 的 RoPE 表 | suspected | 显式传 `head_dim != D//Hq` 时，表的末轴和 Q/K 头宽对不上 | 建表用 `config.head_dim`，不要重复 `D//Hq` |
| BUG-09 | `NalantianyiForCausalLM` 的 `_tied_weight_keys` | confirmed | 字段名少了 `s`；且构造后没有 `post_init` | 框架按 `_tied_weights_keys` 识别共享；保存/加载会受影响 |
| BUG-10 | `NalantianyiForCausalLM.forward` | confirmed | `logits_to_keep>0` 时 logits 只有最后 k 格，labels 还是全长 | 训练时要么不裁 logits，要么同步裁 labels/移位 |
| BUG-11 | `generate` 的 `past_len` | confirmed | 第二轮把整数当 `past_key_values`，模型索引时报错 | `past_len` 只用于切片；传给 forward 的应是 cache 列表 |
| BUG-12 | `generate` 的 `num_return_sequeces` | api | 用 HF 风格 `num_return_sequences` 调用时不会生效 | 统一拼写/兼容 kwargs |
| BUG-13 | `generate` 的 top-k | edge | `top_k > V` 时 `torch.topk` 报错 | `k = min(top_k, V)` |
| BUG-14 | `generate` 的 top-p | confirmed | `scatter` 用浮点 `sorted_logits` 做索引，且 mask 形状不对 | 索引用 `sorted_indices`；mask 要右移一位，保留首次越过的项 |
| BUG-15 | `generate` 的 return | api | 返回键是 `generated:ids`，不是 `generated_ids` | 统一接口；返回值语义也要明确是整段还是新增 |
| BUG-16 | `generate` 的 attention_mask 增长 | suspected | 带 cache 时 mask 长度和 key 长度可能对不上 | mask 要覆盖 `P+T`；只在需要 padding 时传 |
| EDGE-01 | `NalantianyiModel.forward` 的 `zip` | edge | cache 列表比层数短时静默截断，后面的层不执行 | 显式检查长度，或不用 zip |
| DIFF-01 | `RMSNorm.forward` | diff | 先把归一化结果转回 x 的 dtype，再乘 gamma | MiniMind 在乘完 gamma 后统一转；数值路径不同 |
| DIFF-02 | `Attention` 的 `q_norm/k_norm` | diff | 模块建了但 forward 没调用 | MiniMind 会在拆头后按头做 Q/K RMSNorm；确认是否有意省略 |
| BUG-06 | `MOEFeedForward.exports` | diff | 专家列表叫 `exports`，`get_model_params` 按 `mlp.experts` 找 | 命名不一致导致 active 参数统计失真；统一命名或改统计 |

### 修复顺序

```text
T1/T2 -> 01 -> 02 -> 03/04 -> 05 -> 08 -> 07 -> 09 -> 10 -> 11 -> 14 -> 13/15/16
```

每修一个，跑一次对应测试；不要一次改十个。

---

## 2. model/model_lora.py

| ID | 位置 | 状态 | 现象 | 概念/提示 |
|---|---|---|---|---|
| BUG-L1 | `LoRA.forword` | confirmed | 调用 `layer2(x)` 时 `NotImplementedError` | `nn.Module.__call__` 走 `forward`；方法名拼错了 |
| BUG-L2 | `load_lora` / `save_lora` | confirmed | 适配器静默不加载/键名对不上 | DDP 前缀是 `module.`，不是字面量 `module.x`；局部键还要去掉 `{name}.lora.` |
| BUG-L3 | `save_lora` 的 else 分支 | confirmed | state_dict 里存的是方法对象 | `.float` 少了 `()` |
| BUG-L4 | `apply_lora` 的遍历 | edge | r 等于层宽度时，新挂的 A/B 也是方阵，可能被 `named_modules` 继续选中 | 先收集目标层，再挂；或按名字筛选 |

### 建议验证

1. `apply_lora` 后，初始输出应与基座一致（B=0）。
2. `save_lora` -> `load_lora` -> 同一输入输出一致。
3. `merge_lora` 前后误差 < 1e-3（fp16）。
4. 模拟 `module.` 前缀的 state_dict，确认能加载。

---

## 3. dataset/lm_dataset.py

| ID | 位置 | 状态 | 现象 | 概念/提示 |
|---|---|---|---|---|
| BUG-D1 | `SFTDataset.create_chat_prompt` | confirmed | `apply_chat_template(..., tokenizer=False, ...)` 参数名错 | 参数是 `tokenize`；否则返回的是 ID 列表，不是字符串 |
| BUG-D2 | `SFTDataset.generate_labels` | confirmed | `start = i = len(self.bos_id)`，标签从错误位置开始 | 应该是 `start = i + len(self.bos_id)`；i 不能回退 |
| BUG-D3 | `SFTDataset.create_chat_prompt` 的 tools | suspected | 非字符串 tools 会被 `json.loads` 二次解析 | 已是 list/dict 时不要再 loads |
| BUG-D4 | `DPODataset.generate_loss_mask` | confirmed | 上界用了 `len(input_ids)`，把 PAD/后续 token 也计分 | 上界应是 `end + len(self.eos_id)` |
| EDGE-D1 | `SFTDataset.__getitem__` 截断 | edge | 截断把 assistant 头切掉时，labels 全 `-100` | 整批无有效目标时 loss 可能 NaN；加保护或过滤 |

### 建议验证

- 用真实 tokenizer 渲染一条两轮对话，打印 `input_ids/labels`，逐位置核对。
- 确认 user token 的 label 是 `-100`，assistant 正文和 EOS 有值。
- 构造超长样本，确认截断后至少保留一个 assistant 头。

---

## 4. trainer/trainer_utils.py 与路径

| ID | 位置 | 状态 | 现象 | 概念/提示 |
|---|---|---|---|---|
| BUG-T3 | `get_model_params` | diff | 找 `mlp.experts.0.`，模型里叫 `exports` | active 参数估算会退化为总量 |
| NOTE-T1 | `lm_checkpoint` 默认 `save_dir` | diff | 默认 `../checkpoints`，部分脚本用 `out/` | 统一目录，或在 CLI 显式传 |
| NOTE-T2 | `init_model` 默认 `save_dir` | diff | 默认 `../out`，训练脚本 checkpoint 在 `../checkpoints` | 从权重恢复时容易找不到文件 |
| NOTE-T3 | 运行目录 | diff | trainer 默认从 `trainer/` 运行，数据在 `../dataset` | README/脚本要写清 cwd |

---

## 5. 怎么用这份清单

1. 先修 0 节的硬阻塞；否则什么都跑不起来。
2. 再按 1 节的顺序修模型；每修一个，跑最小形状测试。
3. LoRA 放到 SFT 跑通之后；否则分不清是基座还是适配器的问题。
4. 数据集的 bug 放到第一次 SFT 之前修；label 错了，loss 曲线会骗你。
5. 修完一个，在 `docs/journal-template.md` 记：现象、假设、验证、结论。

> 代码里的 `# BUG-xx` 只是索引；不要在没有测试的情况下凭注释改代码。
