# handbook

这是本仓库的唯一教学文本。代码里不再写教学注释；每一章通过 `code-map.md` 指向具体符号。

## 当前状态

- 代码里的 `#` 注释和教学 docstring 已全部删除。
- 不保留归档；旧注释已按你的决定删除。
- 代码逻辑未改；只删了注释和 docstring。
- 第一课已就绪：[00-如何学习](00-如何学习.md)、[01-环境与心智模型](01-环境与心智模型.md)、[Lab 01](../labs/llm/01-tensor-autograd/README.md)。
- 章节、labs、tests 继续按 [整体方案](../docs/handbook-plan.md) 逐步补齐。

## 怎么用

1. 先读 [整体方案](../docs/handbook-plan.md) 和 [阅读指南](../docs/reading-guide.md)。
2. 按 `progress.md` 的顺序推进；不要按文件顺序读代码。
3. 每章配合 `code-map.md` 找到符号，再读代码。
4. 每个概念先在 `labs/` 从空白写，再看真实代码。
5. 测试失败就是下一步任务；不要先看答案。

## 代码约定

- 代码里没有教学注释；解释在章节里。
- 引用代码只写符号，例如 `model/model.py::Attention.forward`，不写行号。
- 真实代码的已知 bug 用 `tests/` 的 failing test 固定，作为 debug challenge。
- VL/Omni 的代码不在本仓库：后续另起仓库，以官方 MiniMind-V / MiniMind-O、Qwen-VL / Qwen-Omni 为基础；本仓库只保留概念、实验设计、评测和迁移笔记。

## 目录

```text
handbook/
  README.md
  00-如何学习.md
  01-环境与心智模型.md
  code-map.md      # 符号 -> 章节 -> 测试 -> lab
  progress.md      # 进度和门槛
  appendices/
    answers-01.md
  ...              # 后续章节按整体方案补
```
