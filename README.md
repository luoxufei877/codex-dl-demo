# PyTorch 二分类 MLP 示例

这是一个从零开始的最小 PyTorch 深度学习示例项目。项目使用合成二维数据训练一个小型 MLP，完成二分类任务，不下载任何外部数据集。

## 项目结构

```text
src/
  data.py       # 生成合成数据和 DataLoader
  model.py      # 定义简单 MLP
  train.py      # 训练入口
  evaluate.py   # accuracy 计算函数
tests/
  test_data.py  # 数据 shape 测试
  test_model.py # 模型输入输出 shape 测试
```

## 环境

项目使用已有虚拟环境 `.venv`。PyTorch 已安装时，不需要重新安装。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 训练模型

```powershell
.\.venv\Scripts\python.exe -m src.train --epochs 20
```

训练脚本会自动选择 `cuda` 或 `cpu`，并在每个 epoch 打印训练 loss 和验证 accuracy。
