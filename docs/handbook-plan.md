# 学习手册整体方案：从 MiniMind 到 VL / Omni

## 0. 一句话

把仓库从「带大量注释的代码」改造成四层系统：

> **手册负责讲，代码负责留白，测试负责契约，实验负责证据。**

代码里不再放教学注释；每章的学习内容、形状账本、公式、实验和 bug hunt 都放在 `handbook/`。你按章节一步步做，做完 LLM 再进 VL，最后进 Omni。

---

## 1. 目标与成功标准

### 目标

- 以 MiniMind 为基线，完整走一遍 **tokenizer → Transformer → pretrain → SFT → LoRA/DPO → 评测/部署**。
- 再沿着同一条主线扩展到 **VL（图像）** 和 **Omni（音频/视频/任意模态）**。
- 每一章都能产出：可运行代码、通过的测试、一个实验记录、一段能讲给别人听的解释。

### 成功标准

做完 LLM 阶段，你能：

1. 关掉参考代码，从空白写出 attention/block/loss/generate，并通过测试。
2. 用 26M MiniMind 跑通 pretrain + SFT，解释每个超参和 loss 曲线。
3. 用 LoRA/DPO 做一次适配，解释秩、beta、KL 和 merge。
4. 在 Qwen3 上复现 LoRA SFT + vLLM 部署。
5. 写一份 2 页实验报告，并能 review 别人的训练代码。

做完 VL 阶段，你能：

1. 解释图像如何变成 token、ViT/CLIP 编码器、projector 的作用。
2. 画出 LLaVA 式多模态 LLM 的数据流和训练三阶段。
3. 从零训练一个 tiny VLM，或在 Qwen-VL 上做 LoRA。
4. 用 MMBench/VQAv2 子集做评测和错误分析。

做完 Omni 阶段，你能：

1. 解释音频波形 → mel → Whisper encoder → 语音 token 的链路。
2. 解释视频帧采样、时序融合、任意模态到任意模态的架构。
3. 从零训练一个 tiny audio-text 模型，或在 Qwen-Omni 上做 LoRA。
4. 评测 ASR/audio QA，分析延迟和模态瓶颈。

---

## 2. 新方式：四层 + 五条原则

### 四层

| 层 | 位置 | 作用 |
|---|---|---|
| 手册层 | `handbook/` | 讲原理、给图、给形状、给实验；唯一教学文本 |
| 代码层 | `model/`、`trainer/`、`dataset/`、`scripts/` | 干净代码，无教学注释；是“读完章节后要对照的实物” |
| 练习层 | `labs/` | 从空白写的小实现，配 TODO 和测试 |
| 契约层 | `tests/` | 可执行规范；真实代码是否“对”，由它说了算 |

### 五条原则

1. **代码留白。** 代码里只留类型标注和必要的模块入口，不写“这里发生了什么”的长注释。
2. **章节驱动。** 阅读顺序由 `handbook/` 决定，不由文件顺序决定。
3. **测试即文档。** 每个概念都有一个可运行的断言；测试失败就是下一步任务。
4. **实验即证据。** 每章至少一个“只改一个变量”的实验，先预测再跑。
5. **螺旋上升。** 同一个概念在 toy → MiniMind → Qwen → VL → Omni 五个精度层重复出现。

---

## 3. 仓库结构

```text
handbook/
  README.md                  # 学习路线、进度、如何使用
  00-如何学习.md
  01-环境与心智模型.md
  02-tokenizer与数据.md
  03-embedding与位置.md
  04-attention.md
  05-ffn与moe.md
  06-block与残差.md
  07-lm-head与loss.md
  08-训练循环.md
  09-生成与采样.md
  10-pretrain.md
  11-sft.md
  12-lora-dpo-distill.md
  13-qwen与部署.md
  14-capstone-llm.md
  vl/
    00-多模态总览.md
    01-图像token与ViT.md
    02-视觉编码器.md
    03-projector与对齐.md
    04-多模态LLM架构.md
    05-训练数据与评测.md
    06-高效VL.md
  omni/
    00-全模态总览.md
    01-音频与Whisper.md
    02-语音token与codec.md
    03-视频与时序.md
    04-any-to-any架构.md
    05-训练数据与评测.md
    06-部署与延迟.md
  appendices/
    公式表.md
    术语表.md
    常见误区.md
  code-map.md               # 符号 -> 章节 -> 测试 -> lab
  progress.md               # 进度勾选

labs/
  llm/01-tensor-autograd/
  llm/02-tokenizer/
  llm/03-attention/
  ...
  vl/01-patchify/
  vl/02-projector/
  omni/01-mel/
  ...

tests/
  llm/test_attention.py
  vl/test_projector.py
  omni/test_mel.py
  ...

model/ trainer/ dataset/ scripts/   # 干净代码
```

**不重命名现有目录。** 先保持 `model/`、`trainer/`、`dataset/`、`scripts/` 不变，避免 import 和路径连锁修改；手册用 `code-map.md` 映射到符号。

---

## 4. 章节模板

每章固定 10 个小节，控制在 15-25 分钟阅读 + 1-2 小时动手：

```text
# 04 Attention

> 本章结束时你能：...
> 前置：03 / 02
> 代码：model/model.py::Attention
> 契约：tests/llm/test_attention.py
> Lab：labs/llm/03-attention

## 1. 先回答三个问题
## 2. 一张图
## 3. 最小数学（只留必要公式）
## 4. 形状账本
## 5. 从零实现（lab 的 TODO）
## 6. 读真实代码（5 个定位问题，不贴大段代码）
## 7. 实验：只改一个变量
## 8. Debug challenge
## 9. 自测 10 题（答案在 appendix）
## 10. 出口：你现在能解释什么
```

写作规则：

- 每节不超过 1 屏；公式超过 8 行就拆到 appendix。
- 代码引用只写符号，不写行号；行号会漂移。
- 每个概念至少一个“常见误区”。
- 每章至少一个“去掉它会怎样”的消融。
- 不写“完整推导”；写“最小必要推导 + 一个手算”。

---

## 5. 代码与注释策略

### 5.1 直接删除（已确认不保留归档）

- 不建 archive、不打注释 tag；旧注释不再保留。
- 需要复述某个概念时，以 `docs/concepts/` 和章节重写为准，不回捞旧注释。
- 代码已经清空注释；后续只做校验，不再新增教学注释。

### 5.2 删除策略

- **删除所有 `#` 教学注释。**
- **保留类型标注、变量名；不保留教学 docstring。**
- Docstring 已确认一起删：它们属于字符串，删改会改变 AST；旧内容不保留，手册按 `docs/concepts/` 的现有材料重写。
- 每个文件顶部允许 1-2 行“章节入口”，例如：
  ```python
  # 章节: handbook/04-attention.md | 契约: tests/llm/test_attention.py
  ```
  如果你希望连这 1 行也不要，也可以去掉，完全靠 `code-map.md`。

### 5.3 代码地图

`handbook/code-map.md` 维护：

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `RMSNorm.forward` | 03 | `tests/llm/test_model_contract.py::test_rmsnorm` | `labs/llm/02-rmsnorm` |
| `Attention.forward` | 04 | `tests/llm/test_attention.py` | `labs/llm/03-attention` |
| `NalantianyiForCausalLM.forward` | 07 | `tests/llm/test_loss.py` | `labs/llm/04-loss` |
| `generate` | 09 | `tests/llm/test_generate.py` | `labs/llm/05-generate` |

规则：**只写符号，不写行号。**

### 5.4 测试即文档

- 测试用 tiny 配置（D=64、2 层、4 头、2 KV 头、V=128），CPU 可跑。
- 每个测试文件对应一章；失败信息写“下一步该看哪一节”。
- 真实代码的 bug 先写成 failing test，再作为章节的 debug challenge。

---

## 6. LLM 路线

| 阶段 | 章节 | 核心概念 | Lab | 真实代码 | 产出 |
|---|---|---|---|---|---|
| L0 | 00-01 | 学习系统、tensor/autograd/训练循环 | 01 | — | 20 行训练循环 |
| L1 | 02 | tokenizer、special token、数据格式 | 02 | dataset/ | 一条样本的 ID/label |
| L2 | 03 | embedding、RoPE、位置 | 03 | model.py | 手算旋转 |
| L3 | 04 | QKV、mask、MHA/GQA、KV cache | 04 | Attention | 空白实现 attention |
| L4 | 05 | SwiGLU、MoE、路由/aux loss | 05 | FFN/MoE | 手算 aux loss |
| L5 | 06 | pre-norm、残差、初始化 | 06 | Block | 消融残差 |
| L6 | 07 | lm_head、weight tying、loss 移位 | 07 | CausalLM.forward | 手算 loss |
| L7 | 08 | AMP、grad accum/clip、AdamW、checkpoint | 08 | trainer_utils | 复现一次训练 |
| L8 | 09 | temperature/top-k/top-p、cache | 09 | generate | 采样对比 |
| L9 | 10 | pretrain 数据、规模、评测 | 10 | train_pretrain | 26M checkpoint |
| L10 | 11 | chat template、SFT label mask | 11 | train_full_sft | SFT 前后对比 |
| L11 | 12 | LoRA、DPO、蒸馏 | 12 | model_lora/train_* | adapter + win rate |
| L12 | 13 | Qwen、PEFT/TRL、vLLM、评测 | 13 | scripts/ | Qwen LoRA endpoint |
| L13 | 14 | capstone | — | 全部 | 2 页报告 + demo |

**螺旋层：**

| 层 | 模型 | 目的 |
|---|---|---|
| L1 toy | 2 层 64 维 | 机制，CPU 可跑 |
| L2 MiniMind | 26M | 真实训练/数据/评测 |
| L3 Qwen | 0.6B-8B | 迁移到工业模型 |
| L4 VL | tiny / Qwen-VL | 多模态 |
| L5 Omni | tiny / Qwen-Omni | 全模态 |

---

## 7. VL 路线

> **代码决策：VL 不在本仓库实现。** 后续另起仓库，以官方 MiniMind-V / Qwen-VL 为基础；本仓库只保留概念章节、实验设计、评测和迁移笔记。下表的 `model/*`、`train_vl_*` 指独立仓库。

| 章节 | 核心概念 | Lab | 真实代码/模型 | 产出 |
|---|---|---|---|---|
| V0 | 多模态总览：token 化、对齐、融合 | — | — | 一张架构图 |
| V1 | 图像 → patch → ViT | patchify + tiny ViT | model/vision.py | 图像分类 |
| V2 | CLIP/SigLIP 对比学习 | image-text retrieval | 预训练编码器 | Recall@k |
| V3 | projector：MLP/Q-Former/Perceiver | 2 层 MLP projector | model/projector.py | 对齐 loss |
| V4 | LLaVA 式多模态 LLM | 图像 token + 文本 token | model/multimodal.py | tiny VLM |
| V5 | 训练三阶段、数据、评测 | caption/VQA 子集 | train_vl_* | MMBench/VQAv2 |
| V6 | 高效 VL：分辨率、token 压缩、LoRA | token 压缩消融 | Qwen-VL LoRA | 延迟/显存报告 |

**关键问题：**

- 图像 token 和文本 token 如何共享位置/注意力？
- projector 为什么用 MLP，什么时候用 Q-Former？
- 对齐阶段和 SFT 阶段的数据、loss 有什么不同？
- 视觉 token 太多时，如何压缩而不掉点？

---

## 8. Omni 路线

> **代码决策：Omni 不在本仓库实现。** 后续另起仓库，以官方 MiniMind-O / Qwen-Omni 为基础；本仓库只保留概念章节、实验设计、评测和迁移笔记。下表的 `model/*`、`train_omni_*` 指独立仓库。

| 章节 | 核心概念 | Lab | 真实代码/模型 | 产出 |
|---|---|---|---|---|
| O0 | 全模态总览：任意输入/输出 | — | — | 架构图 |
| O1 | 波形 → mel → Whisper encoder | mel + tiny audio encoder | model/audio.py | 音频分类 |
| O2 | 语音 token / codec | 量化/重建 | model/codec.py | 重建误差 |
| O3 | 视频：帧采样、时序融合 | 帧采样 + temporal pooling | model/video.py | 视频分类 |
| O4 | any-to-any：编码器 + LLM + 解码器 | tiny audio-text | model/omni.py | 语音问答 |
| O5 | 训练：ASR/TTS/audio QA、数据、评测 | 小数据 SFT | train_omni_* | WER/MOS |
| O6 | 部署：流式、延迟、显存 | 流式 demo | Qwen-Omni LoRA | 延迟报告 |

**关键问题：**

- 音频是连续信号，怎样变成离散 token？codec 和 Whisper 的区别？
- 视频是“多帧图像”还是“时空 token”？什么时候用哪种？
- 任意模态输出时，LLM 只生成文本 token，语音/图像由谁解码？
- 流式场景下，延迟瓶颈在编码器、LLM 还是解码器？

---

## 9. 实施阶段

### P0：骨架（2-3 天）

1. 确认代码已清空 `#` 注释和教学 docstring（本仓库已完成）。
2. 用 AST/token 校验逻辑未变。
3. 建 `handbook/`、`labs/`、`tests/` 骨架。
4. 写 `handbook/README.md`、`00-如何学习.md`、`01-环境与心智模型.md`。
5. 写 `code-map.md`、`progress.md`、章/ lab / test 模板。
6. 建 CI：`compileall` + `pytest` + 文档链接检查。

### P1：LLM 核心（3-4 周）

- 章节 02-09；labs 02-09；tests 覆盖 attention/block/loss/generate。
- 修到 `pytest` 绿；MiniMind 能过拟合 1 个 batch。
- 产出：核心代码干净、测试通过、每章一个实验。

### P2：训练与适配（2-3 周）

- 章节 10-13；pretrain/SFT/LoRA/DPO/蒸馏；Qwen LoRA + vLLM。
- 产出：26M checkpoint、SFT 对比、adapter、Qwen endpoint。

### P3：岗位迁移（1-2 周，可并行）

- embedding/rerank/decision 三个小专题，复用同一套“章节 + lab + 测试 + 实验”模板。
- 产出：Recall@10 / nDCG / AUC 报告。

### P4：VL（3 周，独立仓库）

- V0-V6 的章节、实验设计、评测方案写在本仓库 handbook；labs 和代码放独立仓库。
- 以官方 MiniMind-V / Qwen-VL 为基础；本仓库只保留迁移笔记和评测表。

### P5：Omni（3 周，独立仓库）

- O0-O6 的章节、实验设计、评测方案写在本仓库 handbook；labs 和代码放独立仓库。
- 以官方 MiniMind-O / Qwen-Omni 为基础；本仓库只保留迁移笔记和评测表。

### P6：Capstone（1-2 周）

- 三选一：领域 LLM / 检索栈 / 多模态助手。
- 产出：可复现 repo、README、2 页报告、demo。

**总时长：** 10-12h/周约 14-18 周；15-20h/周约 10-12 周；6-8h/周约 20-24 周。LLM 阶段是硬门槛，VL/Omni 可以后置。

---

## 10. 质量门槛

每章必须过：

- [ ] 读完（15-25 分钟），能回答章首 3 个问题。
- [ ] Lab 从空白写，测试通过。
- [ ] 真实代码契约测试通过。
- [ ] 完成一个只改一个变量的实验，并写 5 行记录。
- [ ] 能 5 分钟讲清“为什么这样设计、去掉会怎样”。

没有过门槛，不进下一章。宁可拉长到 20 周，也不要“看完了但写不出”。

---

## 11. 风险与取舍

| 风险 | 对策 |
|---|---|
| 删注释丢知识 | 已接受；按 `docs/concepts/` 现有材料重写，不保留归档 |
| 手册变成另一本教材 | 每章强制 lab/test/实验，不写长推导 |
| 代码 bug 太多 | 先写 failing test，再作为 debug challenge；LLM 阶段结束前必须绿 |
| 范围太大 | LLM 绿了才开 VL；VL 绿了才开 Omni |
| 16GB 显存 | tiny 模型 + QLoRA + 小分辨率/短音频 |
| 版本漂移 | pin transformers/torch；modern 栈单独 venv |
| 时间不够 | 核心 LLM 必做；VL/Omni 可后置；RL/agent 可选 |

---

## 12. 批准后前三天

**Day 1：清空与校验**

1. 确认代码已清空 `#` 注释和教学 docstring（已完成）。
2. 用 AST/token 校验逻辑未变。
3. 建 `handbook/`、`labs/`、`tests/` 骨架。

**Day 2：模板与地图**

1. 写章模板、lab 模板、test 模板。
2. 写 `code-map.md` 的第一版（先覆盖 model.py）。
3. 写 `progress.md`。

**Day 3：前两章 + 第一个 lab**

1. 写 `00-如何学习.md`、`01-环境与心智模型.md`。
2. 写 `labs/llm/01-tensor-autograd/` 和对应测试。
3. 跑 `pytest`，确认第一个 lab 能红→绿。

---

## 13. 已确认的两个点

1. **Docstring 已一起删。** 代码里现在没有任何 `#` 注释和教学 docstring；不保留归档，手册按 `docs/concepts/` 重写。
2. **VL/Omni 代码用官方仓库，另起仓库。** 本仓库的 handbook 只保留概念章节、实验设计、评测和迁移笔记；不在这里实现 VL/Omni 的模型和训练代码。
