# 冒烟测试记录

运行日期：2026-10-12。Python `3.9.18`，NumPy `2.0.2`。

## 命令

```bash
python -m unittest discover -s tests -v
python tools/smoke_test.py
python -m compileall -q objbridge preprocess language retrieval tools
for script in scripts/*.sh configs/paths.example.sh; do bash -n "$script"; done
```

## 实际结果

| 检查 | 结果 |
|---|---|
| 融合、并列规则、GT 缺失/重复、语言对齐及模块隔离 | 8 项通过 |
| OpenShape / ULIP-2 / Uni3D 对象与文本 CLI | 6 个入口通过 |
| Max lifting 与完整 Gallery | 合成向量结果符合预期 |
| 56 设置缓存及哈希验证 | 224 个文件通过 |
| 验证集选参 → 评价 → LaTeX 输出 | 通过 |
| 缺少 Gallery 场景的排名 | 按预期拒绝 |
| 含空格的输入/输出路径 | 通过 |
| Python 编译 / Shell 语法 / 文档链接 | 通过 |
| 真实模型权重与 GPU 推理 | 未运行 |
| 真实数据集性能复现 | 未运行 |

合成测试的准确率不是实验结果。测试使用临时目录，不覆盖已有缓存，
不下载模型，也不改变参考指标断言；仅在合成 smoke 调用中显式跳过参考数值比较。

## 发现的运行边界

当前官方 OneFormer3D 测试入口不支持旧包装器要求的实例导出参数。
完整特征复现需复用预测实例，或提供支持导出的源码版本。
只修改路径无法解决这一接口差异。配置示例见 [PATHS.md](PATHS.md)。
