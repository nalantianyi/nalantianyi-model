# 自测答案 01

先自己写，再对照。答案不只给结论，也给“为什么”。

## A1. x [4,2] @ W [8,2].T 的形状？

<code>W</code> 是 <code>[8,2]</code>，<code>W.T</code> 是 <code>[2,8]</code>。

    [4,2] @ [2,8] -> [4,8]

所以输出是 <code>[4,8]</code>：4 个样本，每个样本 8 个隐藏单元。

## A2. softmax 为什么要先减 max？

softmax 对“整体平移”不变：

    softmax(x) = softmax(x - c)

取 <code>c = max(x)</code> 后，最大的指数是 <code>exp(0)=1</code>，不会溢出。  
不减 max 时，<code>exp(1000)</code> 会变成 <code>inf</code>，再除可能得到 <code>nan</code>。

## A3. 为什么每轮要 zero_grad？

PyTorch 的 <code>.grad</code> 是累加的。  
如果不清空，上一轮的梯度会和这一轮相加，参数更新方向就被污染了。

训练循环顺序：

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

## A4. backward() 到底算了什么？

从标量 loss 出发，沿计算图反向应用链式法则，算出 loss 对每个 <code>requires_grad=True</code> 的张量的偏导，写进 <code>.grad</code>。

它不更新参数；更新是 <code>optimizer.step()</code> 做的。

## A5. 为什么线性模型学不了 XOR？

XOR 不是线性可分的：找不到一条直线把 <code>(0,0),(1,1)</code> 和 <code>(0,1),(1,0)</code> 分开。  
单个 <code>Linear</code> 只能表示线性决策边界，所以 loss 会卡在 <code>ln(2) ≈ 0.693</code> 附近。

加一个隐藏层 + 非线性激活后，模型可以构造非线性边界，才能拟合 XOR。

## A6. * 和 @ 的区别？

- <code>*</code>：逐元素乘，要求形状可广播。
- <code>@</code>：矩阵乘，遵守 <code>[N,K] @ [K,M] -> [N,M]</code>。

把 <code>@</code> 写成 <code>*</code> 是形状错误的常见来源。

## A7. model.train() 和 eval() 影响什么？

影响只在训练/推理行为不同的层：

- <code>Dropout</code>：train 时随机置零，eval 时关闭；
- <code>BatchNorm</code>：train 时用 batch 统计量，eval 时用 running 统计量。

这个 Lab 没有这些层，所以数值不变；但养成习惯：评估前 <code>model.eval()</code>，训练前 <code>model.train()</code>。

## A8. torch.no_grad() 什么时候用？

推理/评估，或手动更新参数时：

    with torch.no_grad():
        param -= lr * grad

它关闭计算图构建，省显存、提速。  
如果你还需要 <code>backward()</code>，不要包在 <code>no_grad</code> 里。

## A9. 什么样的张量算“参数”？

通常是 <code>nn.Parameter</code>，或至少 <code>requires_grad=True</code>，并且注册在 <code>nn.Module</code> 里：

    self.fc1 = nn.Linear(2, 8)
    # fc1.weight / fc1.bias 会自动出现在 model.parameters()

优化器只更新传进去的参数；没注册的张量不会被 <code>model.parameters()</code> 找到。

## A10. 分类为什么常用交叉熵而不是 MSE？

- 交叉熵直接作用于 logits，配合 softmax 的梯度形式干净；
- MSE 作用在概率上时，误差小的时候梯度也小，容易学得慢；
- 交叉熵是分类的 proper scoring rule，和最大似然一致。

这不是“MSE 绝对不行”，而是在分类任务上交叉熵更自然、更稳。

## 复盘

如果你能不看答案讲清 A1-A6，说明最小闭环已经通了；A7-A10 可以在后面训练章节里反复验证。
