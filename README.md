# 基于决策树与多层感知机的鸢尾花分类对比研究

使用 scikit-learn 在 Iris 数据集上训练决策树（Decision Tree）与多层感知机（MLP），对比两种模型在测试集与 5 折交叉验证上的分类性能，并生成可视化图表与实验报告。

## 项目结构

```
.
├── data/iris.csv              # Iris 数据集
├── src/
│   ├── data.py                # 数据加载、划分与标准化
│   ├── models.py              # 决策树 / MLP 构建与评估
│   └── visualization.py       # 混淆矩阵、决策树、损失曲线等绘图
├── scripts/
│   ├── run_pipeline.py        # 主实验流程：训练、评估、保存模型与结果
│   └── plot_report_figures.py # 生成论文用图
├── models/
├── outputs/                   # 指标与图表
├── paper/                     # 实验报告
└── requirements.txt
```

## 环境准备

需要 Python 3.12+。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 运行

```bash
python scripts/run_pipeline.py
```

运行后会在 `models/` 保存 `decision_tree.joblib`、`mlp.joblib`，并在 `outputs/` 生成：

- `metrics.json`：准确率、加权 P/R/F1、混淆矩阵、交叉验证结果等
- `classification_report.txt`：分类报告
- `eda_pairplot.png`、`decision_tree.png`、`confusion_matrix_dt.png`、`confusion_matrix_mlp.png`、`mlp_loss_curve.png`、`model_comparison.png`

## 实验设置

- 数据：Iris（150 条样本，3 类，4 个特征）
- 划分：80% / 20%，分层抽样，`random_state=42`
- 决策树：`max_depth=3`
- MLP：隐藏层 `(16, 8)`，ReLU，Adam，`alpha=1e-4`，`learning_rate_init=0.01`，`max_iter=1000`
- MLP 输入经 `StandardScaler` 标准化
- 评估：测试集指标 + 5 折交叉验证准确率

## 当前结果

| 模型 | 测试集准确率 | 加权 F1 | 5 折交叉验证准确率 |
| --- | --- | --- | --- |
| 决策树 | 0.9667 | 0.9666 | 0.9333 ± 0.0204 |
| MLP | 0.9333 | 0.9333 | 0.9417 ± 0.0333 |
