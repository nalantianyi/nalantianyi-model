# nalantianyi-model

手敲 MiniMind 的实践仓：代码 + tests + 该仓特有实现。概念与原理在教材仓 [LLM](../../LLM/README.md)，实现对照在 [附录 A](../../LLM/附录-MiniMind.md)。

## 结构

~~~text
model/      模型定义与 LoRA
dataset/    数据与 label mask
trainer/    预训练、SFT、LoRA、DPO、GRPO、蒸馏、Agent
scripts/    转换、服务、demo、评测入口
tests/      契约测试（按教材章节组织）
~~~

## WSL 环境

**本仓的 Python 环境和训练只能在 WSL 跑（5070 Ti）**；Mac 只读代码、改文档。

在 WSL 的项目根目录执行。以下用 Python 3.12，`.venv` 是项目自己的虚拟环境。Ubuntu 24.04 如果还缺解释器、venv 模块或编译工具，先执行 `sudo apt update`，再执行 `sudo apt install python3.12 python3.12-venv python3.12-dev build-essential`。

~~~bash
pwd
python3.12 --version

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip config --site set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
python -m pip install --upgrade pip

# RTX 5070 Ti 使用 PyTorch 官方 cu128 构建
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
python -m pip check
~~~

核对 GPU：

~~~bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))'
~~~

## 跑

~~~bash
# 契约测试
python -m pytest -q

# 训练入口
python trainer/train_pretrain.py --help
python trainer/train_full_sft.py --help

# 推理 / 服务
python scripts/chat_api.py --help
~~~

训练脚本的参数和路径以 argparse 输出为准；数据放外部目录，不进 Git。

## 教材

- 概念与原理：[LLM 教材](../../LLM/README.md)
- MiniMind 实现对照：[附录 A](../../LLM/附录-MiniMind.md)
