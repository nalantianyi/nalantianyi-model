# nalantianyi-model
自己手敲大模型，基于minimind的学习

## WSL 虚拟环境

在 WSL 的项目根目录执行。以下用 Python 3.12，`.venv` 是项目自己的虚拟环境。Ubuntu 24.04 如果还缺解释器、venv 模块或编译工具，先执行 `sudo apt update`，再执行 `sudo apt install python3.12 python3.12-venv python3.12-dev build-essential`。当前清单中的 `ujson==5.10.0` 已提供 Python 3.12 的预编译 wheel（manylinux / macOS arm64），无需再从源码构建。

```bash
# 确认已进入包含 requirements.txt 的项目目录
pwd
python3.12 --version

# 创建并激活项目环境
python3.12 -m venv .venv
source .venv/bin/activate

# --site 将清华源写进当前虚拟环境的 pip 配置
python -m pip config --site set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
python -m pip install --upgrade pip

# RTX 5070 Ti 使用 PyTorch 官方 cu128 构建，这一条单独指定包源
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128

# 其余依赖按当前 requirements.txt 从清华源安装
python -m pip install -r requirements.txt
python -m pip check
```

如果项目目录还留有旧 uv 环境，先把已有的 `.venv` 改名备份，再创建新的环境。日后进入项目，运行 `source .venv/bin/activate` 即可继续使用。

`python -m pip --version` 显示的路径应在 `.venv` 下。在 WSL 用下面的命令核对 GPU 和实际加载的 CUDA 构建。

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))'
```

预期显示 Torch 2.10.0 的 cu128 构建、RTX 5070 Ti 和位于 CUDA 上的张量。

## 从这里开始

1. [00 如何学习](handbook/00-如何学习.md)
2. [01 环境与心智模型](handbook/01-环境与心智模型.md)
3. [Lab 01：Tensor → autograd → 训练循环](labs/llm/01-tensor-autograd/README.md)

## 参考

- [学习手册整体方案](docs/handbook-plan.md)：从 MiniMind 到 VL/Omni 的整体设计
- [handbook 入口](handbook/README.md)：代码地图、进度
- [docs/README.md](docs/README.md)：文档索引；旧稿与新入口的区分
- [Transformer 主线](docs/concepts/transformer.md)：形状、RoPE、Attention/GQA、loss、generate
- [数据与 Label Mask](docs/concepts/data.md)：Pretrain/SFT/DPO 的数据流
- [LoRA](docs/concepts/lora.md)：低秩、merge、保存/加载
- [Bug 清单](docs/bugs.md)：旧稿；bug 列表和概念提示
- [旧自测答案](docs/answers.md)：旧 A-xx；新答案在 handbook/appendices
