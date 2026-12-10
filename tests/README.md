# tests

可执行规范。真实代码对不对，由这里说了算。

约定：

- 用 tiny 配置（D=64、2 层、4 头、2 KV 头、V=128），CPU 可跑。
- 每个测试文件对应一章；失败信息写"下一步看哪一节"。
- 真实代码的已知 bug 先写成 failing test，作为章节的 debug challenge。
- 运行：`pytest -q`（依赖装好后）。

目录按 `tests/llm/`、`tests/vl/`、`tests/omni/` 组织；VL/Omni 的测试在独立仓库。
