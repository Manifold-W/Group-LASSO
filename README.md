# Group LASSO Solvers

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

一个全面的 Group LASSO 优化算法基准测试库，实现并比较了多种求解器，包括原始方法、对偶方法、ADMM、ALM 等。

[English](#english-version) | [中文](#chinese-version)

---

## 中文版本

### 📖 项目简介

Group LASSO 是一种重要的稀疏优化技术，在统计学习和机器学习中有广泛应用。本项目实现了多种优化算法来求解 Group LASSO 问题：

$$
\min_{x \in \mathbb{R}^{n \times l}} \frac{1}{2} \|Ax - b\|_2^2 + \mu \sum_{i=1}^{n} \|x_i\|_2
$$

其中 $x_i$ 表示矩阵 $x$ 的第 $i$ 行。

### ✨ 主要特性

- **多种求解器实现**：
  - **原始方法**：梯度下降 (GD)、近端梯度下降 (ProxGD)、快速近端梯度下降 (FProxGD)、随机梯度下降 (SGD)
  - **对偶方法**：交替方向乘子法 (ADMM)、增广拉格朗日法 (ALM)
  - **商业求解器**：MOSEK、Gurobi（通过 CVX 和直接接口）

- **高级优化技术**：
  - 连续化策略（Continuation strategy）
  - 多种步长调度（固定、衰减、Barzilai-Borwein）
  - 非单调线搜索（Grippo 准则）
  - 自适应罚因子调整

- **完整的评测框架**：
  - 统一的性能指标
  - 可视化工具
  - 日志记录和结果存储
  - 可配置的求解器参数

### 📦 安装

#### 基础安装

```bash
# 克隆仓库
git clone https://github.com/Manifold-W/Group-LASSO.git
cd Group-LASSO

# 安装依赖
pip install -r requirements.txt
```

#### 可选：商业求解器

如需使用 MOSEK 或 Gurobi，需要单独安装并配置许可证：

```bash
# MOSEK（需要学术或商业许可证）
pip install Mosek

# Gurobi（需要学术或商业许可证）
pip install gurobipy
```

### 🚀 快速开始

#### 运行所有求解器的基准测试

```bash
cd code
python Test_group_lasso.py
```

#### 测试单个求解器

```python
import numpy as np
from utils import generate_data
from gl_ProxGD_primal import gl_ProxGD_primal

# 生成测试数据
x0, A, b, mu, u_true = generate_data(seed=42)

# 配置求解器参数
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50,
    'step_type': 'bb',
    'verbose': True,
    'tol': 1e-6
}

# 运行求解器
x_sol, iters, info = gl_ProxGD_primal(x0, A, b, mu, opts)
print(f"求解完成，迭代次数: {iters}")
print(f"目标函数值: {info['fval']:.6f}")
```

### 📊 求解器对比

| 求解器 | 类型 | 收敛速度 | 内存占用 | 依赖 |
|--------|------|----------|----------|------|
| **gl_cvx_mosek** | 凸优化 | 最快 | 中等 | MOSEK, CVXPy |
| **gl_cvx_gurobi** | 凸优化 | 快 | 中等 | Gurobi, CVXPy |
| **gl_FProxGD_primal** | 一阶方法 | 快 | 低 | NumPy |
| **gl_ProxGD_primal** | 一阶方法 | 中等 | 低 | NumPy |
| **gl_ADMM_primal** | 分裂方法 | 中等 | 低 | NumPy |
| **gl_ALM_dual** | 对偶方法 | 中等 | 低 | NumPy |
| **gl_GD_primal** | 梯度方法 | 较慢 | 低 | NumPy |
| **gl_SGD_primal** | 随机方法 | 较慢 | 极低 | NumPy |

### 🔧 配置

求解器参数可以通过 `code/config/solvers.json` 配置：

```json
{
  "name": "gl_ProxGD_primal",
  "opts": {
    "max_iter_out": 10,     // 外层最大迭代次数
    "mu_0": 10,              // 初始正则化参数
    "beta": 0.05,            // 连续化衰减率
    "max_iter_in": 50,       // 内层最大迭代次数
    "step_type": "bb",       // 步长策略: "fixed", "bb", "diminishing"
    "linesearch": true,      // 是否使用线搜索
    "tol": 1e-6              // 收敛容忍度
  }
}
```

### 📈 性能评测

运行基准测试后，结果将保存在 `code/log/` 目录下。每个求解器都会生成：

- `{solver}_results.json`：详细的数值结果
- `{solver}_solution.npz`：最优解（如适用）

评测指标包括：
- **运行时间**：总求解时间
- **迭代次数**：收敛所需迭代次数
- **目标函数值**：最终目标函数值
- **稀疏性**：解的稀疏度
- **误差**：与真实解的相对误差

### 🧪 算法实现细节

#### 连续化策略

大多数求解器采用连续化策略来提高收敛性：

1. 从较大的 $\mu_0$ 开始
2. 在每次外层迭代中求解子问题
3. 按 $\mu_{k+1} = \beta \cdot \mu_k$ 递减 $\mu$
4. 使用前一个解作为下一个子问题的热启动

#### 步长策略

- **固定步长**：使用理论步长 $\alpha = 1/L$
- **Barzilai-Borwein**：自适应步长基于梯度信息
- **衰减步长**：$\alpha_k = \alpha_0 / \sqrt{k}$

#### 线搜索

支持带 Grippo 准则的非单调线搜索，适合与 BB 步长结合使用。

### 🗂️ 项目结构

```
Group-LASSO/
├── code/
│   ├── gl_ProxGD_primal.py      # 近端梯度下降
│   ├── gl_FProxGD_primal.py     # 快速近端梯度下降
│   ├── gl_GD_primal.py          # 梯度下降
│   ├── gl_SGD_primal.py         # 随机梯度下降
│   ├── gl_ADMM_primal.py        # ADMM 原始方法
│   ├── gl_ADMM_dual.py          # ADMM 对偶方法
│   ├── gl_ALM_dual.py           # 增广拉格朗日法
│   ├── gl_cvx_mosek.py          # CVX + MOSEK
│   ├── gl_cvx_gurobi.py         # CVX + Gurobi
│   ├── gl_mosek.py              # 直接 MOSEK 接口
│   ├── gl_gurobi.py             # 直接 Gurobi 接口
│   ├── utils.py                 # 工具函数
│   ├── Test_group_lasso.py      # 基准测试脚本
│   └── config/
│       └── solvers.json         # 求解器配置
├── doc/                          # 文档
├── requirements.txt              # Python 依赖
├── setup.py                      # 安装配置
├── LICENSE                       # MIT 许可证
└── README.md                     # 本文件
```

### 🤝 贡献

欢迎贡献！请查看 [CONTRIBUTING.md](CONTRIBUTING.md) 了解详情。

### 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

### 👤 作者

**Wu Zekun**

### 📚 参考文献

如果您在研究中使用了本项目，欢迎引用：

```bibtex
@software{group_lasso_solvers,
  author = {Wu, Zekun},
  title = {Group LASSO Solvers: A Comprehensive Benchmark},
  year = {2026},
  url = {https://github.com/Manifold-W/Group-LASSO}
}
```

### 🔗 相关资源

- [Group LASSO 原始论文](https://pages.stat.wisc.edu/~myuan/papers/glasso.final.pdf)
- [CVXPy 文档](https://www.cvxpy.org/)
- [MOSEK 文档](https://docs.mosek.com/)
- [Gurobi 文档](https://www.gurobi.com/documentation/)

---

## English Version

### 📖 Overview

Group LASSO is an important sparse optimization technique widely used in statistical learning and machine learning. This project implements multiple optimization algorithms to solve the Group LASSO problem:

$$
\min_{x \in \mathbb{R}^{n \times l}} \frac{1}{2} \|Ax - b\|_2^2 + \mu \sum_{i=1}^{n} \|x_i\|_2
$$

where $x_i$ denotes the $i$-th row of matrix $x$.

### ✨ Key Features

- **Multiple Solver Implementations**:
  - **Primal Methods**: Gradient Descent (GD), Proximal Gradient Descent (ProxGD), Fast Proximal Gradient Descent (FProxGD), Stochastic Gradient Descent (SGD)
  - **Dual Methods**: Alternating Direction Method of Multipliers (ADMM), Augmented Lagrangian Method (ALM)
  - **Commercial Solvers**: MOSEK, Gurobi (via CVX and direct interfaces)

- **Advanced Optimization Techniques**:
  - Continuation strategy
  - Multiple step size schedules (fixed, diminishing, Barzilai-Borwein)
  - Non-monotone line search (Grippo criterion)
  - Adaptive penalty parameter adjustment

- **Comprehensive Benchmark Framework**:
  - Unified performance metrics
  - Visualization tools
  - Logging and result storage
  - Configurable solver parameters

### 📦 Installation

#### Basic Installation

```bash
# Clone the repository
git clone https://github.com/Manifold-W/Group-LASSO.git
cd Group-LASSO

# Install dependencies
pip install -r requirements.txt
```

#### Optional: Commercial Solvers

To use MOSEK or Gurobi, install separately and configure licenses:

```bash
# MOSEK (requires academic or commercial license)
pip install Mosek

# Gurobi (requires academic or commercial license)
pip install gurobipy
```

### 🚀 Quick Start

#### Run benchmark for all solvers

```bash
cd code
python Test_group_lasso.py
```

#### Test a single solver

```python
import numpy as np
from utils import generate_data
from gl_ProxGD_primal import gl_ProxGD_primal

# Generate test data
x0, A, b, mu, u_true = generate_data(seed=42)

# Configure solver options
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50,
    'step_type': 'bb',
    'verbose': True,
    'tol': 1e-6
}

# Run solver
x_sol, iters, info = gl_ProxGD_primal(x0, A, b, mu, opts)
print(f"Solved in {iters} iterations")
print(f"Objective value: {info['fval']:.6f}")
```

### 📊 Solver Comparison

| Solver | Type | Convergence | Memory | Dependencies |
|--------|------|-------------|--------|--------------|
| **gl_cvx_mosek** | Convex | Fastest | Medium | MOSEK, CVXPy |
| **gl_cvx_gurobi** | Convex | Fast | Medium | Gurobi, CVXPy |
| **gl_FProxGD_primal** | First-order | Fast | Low | NumPy |
| **gl_ProxGD_primal** | First-order | Medium | Low | NumPy |
| **gl_ADMM_primal** | Splitting | Medium | Low | NumPy |
| **gl_ALM_dual** | Dual | Medium | Low | NumPy |
| **gl_GD_primal** | Gradient | Slow | Low | NumPy |
| **gl_SGD_primal** | Stochastic | Slow | Very Low | NumPy |

### 🔧 Configuration

Solver parameters can be configured via `code/config/solvers.json`:

```json
{
  "name": "gl_ProxGD_primal",
  "opts": {
    "max_iter_out": 10,     // Max outer iterations
    "mu_0": 10,              // Initial regularization parameter
    "beta": 0.05,            // Continuation decay rate
    "max_iter_in": 50,       // Max inner iterations
    "step_type": "bb",       // Step size strategy: "fixed", "bb", "diminishing"
    "linesearch": true,      // Use line search
    "tol": 1e-6              // Convergence tolerance
  }
}
```

### 📈 Performance Metrics

After running benchmarks, results are saved in `code/log/` directory. Each solver generates:

- `{solver}_results.json`: Detailed numerical results
- `{solver}_solution.npz`: Optimal solution (if applicable)

Metrics include:
- **Runtime**: Total solving time
- **Iterations**: Number of iterations to convergence
- **Objective value**: Final objective function value
- **Sparsity**: Sparsity level of the solution
- **Error**: Relative error to ground truth

### 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

### 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

### 👤 Author

**Wu Zekun**

### 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{group_lasso_solvers,
  author = {Wu, Zekun},
  title = {Group LASSO Solvers: A Comprehensive Benchmark},
  year = {2026},
  url = {https://github.com/Manifold-W/Group-LASSO}
}
```
