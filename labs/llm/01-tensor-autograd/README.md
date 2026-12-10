# Lab 01：Tensor → autograd → 训练循环

> 目标：从空白实现 linear/softmax/cross_entropy/SGD，并训练一个 2 层 MLP 过拟合 XOR。
>
> 对应教材：LLM 教材 · 阶段 0 · 02 张量 / 03 自动微分 / 04 训练循环  
> 预计：2-3 小时

## 文件

| 文件 | 用途 |
|---|---|
| <code>starter.py</code> | 你在这里写；所有 TODO 都要补 |
| <code>test_lab.py</code> | 不要改；测试就是契约 |
| <code>conftest.py</code> | 让 pytest 找到 starter |

## 运行

在仓库根目录：

    python -m pytest labs/llm/01-tensor-autograd -q

第一次会看到 <code>NotImplementedError</code>；按失败信息逐个补。

## 任务

1. <code>linear(x, w, b)</code>：返回 <code>x @ w.T + b</code>。
2. <code>softmax(logits)</code>：沿最后一维；先减 max，再 exp。
3. <code>cross_entropy(logits, targets)</code>：<code>-log_softmax</code> 取目标，再求平均。
4. <code>sgd_step(param, grad, lr)</code>：返回更新后的参数；不要破坏计算图。
5. <code>MLP</code>：<code>Linear(2,8) → Tanh → Linear(8,2)</code>。
6. <code>train_xor(steps, lr, seed)</code>：返回 <code>model, losses</code>；用 SGD + 交叉熵。

## 形状账本

    X [4,2]
      -> Linear(2,8) -> [4,8]
      -> Tanh        -> [4,8]
      -> Linear(8,2) -> [4,2]
      -> cross_entropy -> scalar

    fc1.weight [8,2], fc1.bias [8]
    fc2.weight [2,8], fc2.bias [2]

## 提示

- <code>linear</code> 的 <code>w</code> 是 <code>[out, in]</code>，所以是 <code>x @ w.T</code>。
- softmax 不减 max 时，<code>exp(1000)</code> 会溢出成 inf。
- <code>cross_entropy</code> 可以用 <code>F.log_softmax</code> + <code>gather</code>，也可以先 <code>softmax</code> 再取 log；前者更稳。
- <code>sgd_step</code> 里用 <code>with torch.no_grad():</code>，否则会建计算图。
- 训练循环顺序：<code>zero_grad → forward → loss → backward → step</code>。

## 三个实验

1. 去掉隐藏层，只留一个 <code>Linear(2,2)</code>：XOR 能学会吗？loss 卡在多少？
2. <code>lr</code> 取 0.01 / 0.1 / 1.0：哪个发散？
3. Tanh 换 ReLU：哪个收敛更快？有没有“死神经元”？

每个实验先写预测，再跑，再写 5 行。

## 出口

- [ ] 测试全绿。
- [ ] XOR loss < 0.05，4 个点全对。
- [ ] 能解释 <code>zero_grad</code>、<code>backward</code>、softmax 减 max。
- [ ] 能解释为什么线性模型学不了 XOR。

## 不要做

- 不要改 <code>test_lab.py</code>。
- 不要复制 <code>model/model.py</code>；这一章还用不到它。
- 不要装 transformers，不要训练 MiniMind。
