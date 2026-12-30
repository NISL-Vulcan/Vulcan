# Vulcan 中文介绍

Vulcan 是一个用于漏洞检测受控实验的可扩展框架，覆盖数据管理、程序分析、模型训练与评估。

## 项目能力

- 支持多种漏洞检测模型与数据集配置
- 提供训练、验证、基准测试与导出命令行入口
- 可通过配置文件驱动实验流程

## 快速开始

建议先阅读英文主文档：

- 项目总览与安装：`README.md`
- 使用说明：`docs/usage.md`
- 架构说明：`docs/architecture.md`

## 常用命令

```bash
pip install -e .
vulcan-train --cfg configs/bigvul_linevul.yaml
vulcan-val --cfg configs/bigvul_linevul.yaml
```

## 说明

本文件仅提供中文简介。英文内容与完整技术细节以 `README.md` 和 `docs/` 文档为准。
