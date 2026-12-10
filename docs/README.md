# docs 索引

## 当前入口

- [handbook 00：如何学习](../handbook/00-如何学习.md)
- [handbook 01：环境与心智模型](../handbook/01-环境与心智模型.md)
- [Lab 01：Tensor → autograd → 训练循环](../labs/llm/01-tensor-autograd/README.md)
- [学习手册整体方案](handbook-plan.md)
- [代码地图](../handbook/code-map.md)
- [学习进度](../handbook/progress.md)

## 旧稿 / 原料

这些文件是写章节时的参考材料，不再作为“代码注释规范”：

- [阅读指南](reading-guide.md)：三遍读法仍可用；其中“注释约定”已废弃。
- [Transformer 主线](concepts/transformer.md)：RoPE/Attention/GQA/loss/generate 的详细稿。
- [数据与 Label Mask](concepts/data.md)：Pretrain/SFT/DPO 的数据流。
- [LoRA](concepts/lora.md)：低秩、初始化、merge。
- [Bug 清单](bugs.md)：bug 列表；代码里已经没有任何 BUG 注释标记。
- [旧自测答案](answers.md)：旧的 A-xx；新答案在 <code>handbook/appendices/</code>。
- [实验记录模板](journal-template.md)：实验记录 + 周复盘。

> 代码现在没有教学注释。不要再用 <code># Q</code> / <code># BUG</code> 这套约定；导航走 <code>handbook/code-map.md</code>，学习走 <code>handbook/</code> 章节。
