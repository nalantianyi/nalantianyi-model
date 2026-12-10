# 代码地图

规则：只写符号，不写行号。行号会漂移，符号不会。

状态：`TODO` 表示章节/测试/lab 还没建；建好后把路径补上。

## model/model.py

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `NalantianyiConfig` | 03 / 07 | TODO | TODO |
| `RMSNorm` | 03 | TODO | TODO |
| `precompute_freqs_cis` | 03 | TODO | TODO |
| `apply_rotary_pos_emb` | 03 | TODO | TODO |
| `repeat_kv` | 04 | TODO | TODO |
| `Attention` | 04 | TODO | TODO |
| `FeedForward` | 05 | TODO | TODO |
| `MOEFeedForward` | 05 | TODO | TODO |
| `NalantianyiBlock` | 06 | TODO | TODO |
| `NalantianyiModel` | 03-06 | TODO | TODO |
| `NalantianyiForCausalLM.forward` | 07 | TODO | TODO |
| `NalantianyiForCausalLM.generate` | 09 | TODO | TODO |

## model/model_lora.py

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `LoRA` | 12 | TODO | TODO |
| `apply_lora` | 12 | TODO | TODO |
| `load_lora` / `save_lora` | 12 | TODO | TODO |
| `merge_lora` | 12 | TODO | TODO |

## dataset/lm_dataset.py

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `pre_processing_chat` / `post_processing_chat` | 02 / 11 | TODO | TODO |
| `PretrainDataset` | 02 / 10 | TODO | TODO |
| `SFTDataset` | 11 | TODO | TODO |
| `DPODataset` | 12 | TODO | TODO |
| `RLAIFDataset` / `AgentRLDataset` | 14（可选） | TODO | TODO |

## trainer/

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `trainer_utils.get_lr` | 08 | TODO | TODO |
| `trainer_utils.init_model` | 08 | TODO | TODO |
| `trainer_utils.lm_checkpoint` | 08 | TODO | TODO |
| `trainer_utils.SkipBatchSampler` | 08 | TODO | TODO |
| `train_pretrain.train_epoch` | 10 | TODO | TODO |
| `train_full_sft.train_epoch` | 11 | TODO | TODO |
| `train_lora.train_epoch` | 12 | TODO | TODO |
| `train_dpo.train_epoch` | 12 | TODO | TODO |
| `train_distillation.train_epoch` | 12 | TODO | TODO |
| `train_ppo` / `train_grpo` / `train_agent` | 14（可选） | TODO | TODO |
| `train_tokenizer.get_texts` | 02 | TODO | TODO |
| `rollout_engine` | 14（可选） | TODO | TODO |

## 入口

| 符号 | 章节 | 契约测试 | Lab |
|---|---|---|---|
| `eval_llm.py` | 13 | TODO | TODO |
| `scripts/convert_model.py` | 13 | TODO | TODO |
| `scripts/serve_openai_api.py` | 13 | TODO | TODO |
| `scripts/web_demo.py` | 13 | TODO | TODO |
| `scripts/eval_toolcall.py` | 14（可选） | TODO | TODO |
| `scripts/chat_api.py` | 13 | TODO | TODO |
