# Project 2 · Iris 分类器可视化

本项目使用 Matplotlib 绘制 Iris 鸢尾花分类器的预测结果。Task 1 比较逻辑回归和随机森林的二维决策区域与类别概率。Task 2 和 Task 3 分别绘制二分类逻辑回归的三维边界和概率分布。Task 4 把决策平面和概率点叠加到同一张图上。

## 文件结构

| 文件或目录 | 用途 |
|---|---|
| `main.py` | 加载数据、训练模型、计算验证准确率，并生成图片 |
| `tasks.py` | 实现二维决策区域、类别概率和三维绘图 |
| `requirements.txt` | Python 依赖清单 |
| `outputs/` | Task 1–4 的七张结果图 |

## 数据来源

Iris 数据集由 `scikit-learn` 的 `load_iris()` 提供，运行时自动加载。Task 1 使用 105 条样本训练、45 条样本验证。Task 2–4 使用 versicolor 和 virginica 各 50 条样本拟合二分类模型。

## 运行方法

在 macOS 的 VS Code 终端中进入项目根目录，依次执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --completed
ls -1 outputs
```

运行结束后，终端会打印两种模型的验证准确率和 `Unfinished plotting calls: 0`。本次实验中，逻辑回归为 **91.11%（41/45）**，随机森林为 **95.56%（43/45）**。

## 输出图片

| 任务 | `outputs/` 中的文件 |
|---|---|
| Task 1 · 决策区域 | `logistic_regions.png`、`forest_regions.png` |
| Task 1 · 类别概率 | `logistic_probabilities.png`、`forest_probabilities.png` |
| Task 2 · 三维决策边界 | `boundary_3d.png` |
| Task 3 · 三维概率分布 | `probability_3d.png` |
| Task 4 · 边界与概率叠加 | `boundary_probability_3d.png` |