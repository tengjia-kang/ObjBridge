# ObjBridge

**ObjBridge: Bridging Object-Level Language–3D Models to Text-to-Scene Retrieval**

[English](README.md) · [完整复现说明](docs/REPRODUCTION.zh-CN.md) · [资源清单](docs/ASSETS.zh-CN.md) · [验证记录](docs/VALIDATION.md)

此独立仓库整理原始 ObjBridge 主方法及 56 配置主表：四个数据集 × 七种全局检索器 × BiGRU/BERT。包含基线训练适配、完整 gallery 排名导出、OneFormer3D 实例导出、OpenShape 特征、冻结语言模型解析和 CPU 融合评测。后续 2D/EVA 等扩展不属于本次发布范围。

数据、权重、词表、规范解析记录和分数缓存均为外部资源，**云盘链接待补充**，当前没有打包真实数据。“无需训练”指添加 ObjBridge 插件，不代表上游模型和全局检索器未经训练。

## CPU 快速开始

从仓库根目录执行，使用 Python 3.10+：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/reproduce_main.sh \
  --cache-root /path/to/objbridge-main-caches \
  --output outputs/main
```

资源目录需要包含 `caches/` 和 `galleries/`，结构见[资源说明](docs/ASSETS.zh-CN.md)。缺少文件会直接报错。输出 `main_results.json`、`main_results.csv`、`table_main.tex`；数值来自实际输入，不硬编码论文结果。合成测试不代表论文实验已复现。

## 方法

Context 与 Target 分别在场景对象中取最大相似度，两者可能匹配不同对象：

`object = 0.5 * max(context @ objects.T) + 0.5 * max(target @ objects.T)`

`final = (1 - alpha) * global + alpha * object`

使用完整 gallery 和原始分数；验证集在 0.00–1.00、步长 0.01 的网格选择 α，依次比较 Rsum、MRR、R@1、较小 α，固定后评测 test。同分保留全局原始排名。论文报告宏平均 Rsum **66.37 → 84.56**，这里只是注明来源的参考值，不能称为本次重新运行结果。历史缓存与 Nr3D 修正版、重新训练结果必须区分。

## 训练与第三方代码

原创发布工具采用 [Apache-2.0](LICENSE)。ESA、VSE++、VSE-Infinity 保留各自许可证。检查到的 CHAN、CRCL、RCL、RoMa 源树没有许可证文件，因此本地副本已独立复制，但被 Git 忽略，**不能在未解决上游授权前直接装进公开压缩包**。干净克隆通过固定版本入口获取：

```bash
python -m tools.fetch_baselines
python -m tools.fetch_baselines --execute
```

本地已经有副本时工具拒绝覆盖。获取公开源码不等于取得重新许可或再分发授权。详见[第三方说明](docs/THIRD_PARTY.md)。这与权重、数据的云盘占位是两件事。

代码目录、三条复现路线、安装环境、训练参数、断点限制、输入输出和故障排查均见[完整中文指南](docs/REPRODUCTION.zh-CN.md)。安装和测试不启动 GPU；训练需要显式设备及 `--execute`。本仓库没有研究队列服务。
