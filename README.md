# Project 2 — 分类器可视化实验

## 1. 项目介绍

本项目基于 NumPy、Matplotlib 和 scikit-learn，对 Iris（鸢尾花）数据集上的分类模型进行可视化。通过绘制二维分类区域、类别概率分布、三维决策平面及三维概率分布，观察不同分类器的预测特点，并利用保存的模型参数进一步可视化模型的学习过程。

## 2. 实验环境与运行方法

### 克隆仓库

```bash
git clone https://github.com/sm1leyK/python-project2-visualization.git
cd python-project2-visualization
```

### 创建虚拟环境

```bash
python -m venv .venv
source .venv/bin/activate
```

### 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 运行程序

```bash
python main.py --completed
```

运行完成后，所有可视化结果将保存在 `outputs/` 目录下。

若四个必做绘图函数均已完成，终端将输出：

```text
Unfinished plotting calls: 0
```

## 3. 项目结构

```text
python-project2-visualization/
├── main.py                  # 主程序及模型训练
├── tasks.py                 # 可视化函数实现
├── requirements.txt         # 项目依赖
├── README.md                # 项目说明
├── data/
│   ├── learning_states.npz  # 各训练阶段的模型参数
│   └── learning_history.csv # 训练及验证准确率
└── outputs/                 # 实验结果图
    ├── logistic_regions.png
    ├── logistic_probabilities.png
    ├── forest_regions.png
    ├── forest_probabilities.png
    ├── boundary_3d.png
    ├── probability_3d.png
    ├── learning_regions.png
    └── learning_accuracy.png
```

## 4. 实验内容与实现方法

数据预处理及模型训练部分基于老师提供的初始代码。本项目主要完成了 `tasks.py` 中的四个可视化函数，并增加了模型训练过程可视化的扩展功能。

### Task 1：不同分类器的比较

选取鸢尾花的花瓣长度和花瓣宽度作为输入特征，对逻辑回归和随机森林两种分类器进行比较。

主要实现内容：

- 使用 `contourf()` 绘制模型预测的分类区域。
- 使用 `scatter()` 绘制真实样本点，并添加类别图例。
- 分别绘制三个类别的预测概率分布图。
- 将概率图的颜色刻度统一为 0～1，便于比较不同类别的预测概率。

实验采用相同的分层数据划分，其中训练集包含 105 个样本，验证集包含 45 个样本。

实验结果如下：

| 分类器  | 正确分类数量 | 验证集准确率 |
| ---- | -----: | -----: |
| 逻辑回归 |  41/45 | 91.11% |
| 随机森林 |  43/45 | 95.56% |

从可视化结果可以观察到，逻辑回归的分类边界较为规则，预测概率变化相对平滑；随机森林的分类边界则较为复杂，呈现出明显的块状特征。在本次验证集上，随机森林的准确率更高。

### Task 2：三维决策边界

选取 Versicolor 和 Virginica 两种鸢尾花，使用以下三个特征进行二分类：

- 花萼宽度（Sepal width）
- 花瓣长度（Petal length）
- 花瓣宽度（Petal width）

通过提取逻辑回归模型的权重和偏置，计算预测概率为 0.5 时对应的决策平面。

使用三维散点图展示真实样本，并利用 `plot_surface()` 绘制半透明决策平面。通过调整平面的坐标生成方式，避免平面超出预期的显示范围。

### Task 3：三维概率分布

使用 `np.meshgrid()` 在三维特征空间中生成 11 × 15 × 11，共 1815 个虚拟采样点。

将采样点输入训练好的二分类模型，获得各个位置属于 Virginica 的预测概率，并使用三维散点图进行可视化。

通过统一 0～1 的颜色映射范围、添加 Colorbar，以及叠加真实观测点，展示模型在整个三维特征空间中的预测概率变化。

Task 2 和 Task 3 均使用全部 100 个非 Setosa 样本训练二分类模型，未进行独立的验证集划分。因此，这两项实验主要用于观察已拟合模型的几何特征和预测行为。

### Task 4：模型学习过程可视化（扩展任务）

本扩展主要研究模型的分类区域和分类准确率如何随训练过程发生变化。

读取 `learning_states.npz` 中保存的各轮训练权重和偏置，使用原训练集拟合的标准化器，在不重新训练模型的情况下还原不同训练阶段的预测结果。

主要实现了以下两项可视化：

- 绘制第 0、15、300 轮训练时的分类区域，观察决策边界的变化。
- 读取 `learning_history.csv`，绘制训练集与验证集的准确率变化曲线。

部分训练阶段的准确率如下：

| Epoch | 训练集准确率 | 验证集准确率 |
| ----: | -----: | -----: |
|     0 | 26.67% | 26.67% |
|    15 | 70.48% | 68.89% |
|   300 | 97.14% | 91.11% |

通过该扩展，可以更加直观地观察模型在训练过程中分类区域的变化，以及分类准确率的提升。

## 5. 实验结果

| 实验任务   | 结果图片                                           |
| ------ | ---------------------------------------------- |
| Task 1 | [逻辑回归分类区域](outputs/logistic_regions.png)       |
| Task 1 | [随机森林分类区域](outputs/forest_regions.png)         |
| Task 1 | [逻辑回归概率分布](outputs/logistic_probabilities.png) |
| Task 1 | [随机森林概率分布](outputs/forest_probabilities.png)   |
| Task 2 | [三维决策边界](outputs/boundary_3d.png)              |
| Task 3 | [三维概率分布](outputs/probability_3d.png)           |
| Task 4 | [不同训练阶段的分类区域](outputs/learning_regions.png)    |
| Task 4 | [训练及验证准确率曲线](outputs/learning_accuracy.png)    |

## 6. 主要使用的 Python 库

- NumPy：数组处理、坐标网格生成及矩阵运算。
- Matplotlib：二维及三维数据可视化。
- scikit-learn：数据集加载、数据预处理及分类模型训练。
