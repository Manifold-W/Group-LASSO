# Group LASSO Algorithms Documentation

## 算法概述 / Algorithm Overview

本文档详细介绍了项目中实现的各种 Group LASSO 求解算法。

This document provides detailed information about the Group LASSO solving algorithms implemented in this project.

## 问题定义 / Problem Definition

Group LASSO 问题的标准形式为：

The standard form of the Group LASSO problem is:

$$
\min_{x \in \mathbb{R}^{n \times l}} \frac{1}{2} \|Ax - b\|_2^2 + \mu \sum_{i=1}^{n} \|x_i\|_2
$$

其中：
- $A \in \mathbb{R}^{m \times n}$ 是观测矩阵
- $b \in \mathbb{R}^{m \times l}$ 是观测向量
- $x \in \mathbb{R}^{n \times l}$ 是要求解的变量
- $\mu > 0$ 是正则化参数
- $x_i$ 表示 $x$ 的第 $i$ 行

## 算法分类 / Algorithm Categories

### 1. 原始方法 / Primal Methods

#### 1.1 梯度下降 (Gradient Descent, GD)

**文件**: `gl_GD_primal.py`

使用平滑化技术处理不可微的 Group LASSO 项：

$$
\|x_i\|_2 \approx \sqrt{\|x_i\|_2^2 + \sigma}
$$

**优点**:
- 实现简单
- 内存占用低

**缺点**:
- 收敛速度较慢
- 需要调整平滑化参数

**推荐参数**:
```python
opts = {
    'max_iter_out': 10,
    'mu_0': 100,
    'beta': 0.1,
    'max_iter_in': 100,
    'step_type': 'bb',
    'sigma_mu': 1e-3,
    'linesearch': True
}
```

#### 1.2 近端梯度下降 (Proximal Gradient Descent, ProxGD/ISTA)

**文件**: `gl_ProxGD_primal.py`

使用近端算子处理不可微项：

$$
x^{k+1} = \text{prox}_{\alpha \mu \|\cdot\|_{1,2}}(x^k - \alpha \nabla f(x^k))
$$

其中近端算子为 Group Soft Thresholding:

$$
\text{prox}_{\lambda \|\cdot\|_{1,2}}(v)_i = v_i \max\left(0, 1 - \frac{\lambda}{\|v_i\|_2}\right)
$$

**优点**:
- 直接处理不可微项
- 保证稀疏性
- 收敛性好

**推荐参数**:
```python
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50,
    'step_type': 'bb',
    'linesearch': True
}
```

#### 1.3 快速近端梯度下降 (Fast Proximal Gradient Descent, FProxGD/FISTA)

**文件**: `gl_FProxGD_primal.py`

使用 Nesterov 加速：

$$
\begin{align}
y^k &= x^k + \frac{t^{k-1} - 1}{t^k}(x^k - x^{k-1}) \\
x^{k+1} &= \text{prox}_{\alpha \mu \|\cdot\|_{1,2}}(y^k - \alpha \nabla f(y^k))
\end{align}
$$

**优点**:
- 加速收敛
- $O(1/k^2)$ 收敛率
- 适合大规模问题

**推荐参数**:
```python
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50
}
```

#### 1.4 随机梯度下降 (Stochastic Gradient Descent, SGD)

**文件**: `gl_SGD_primal.py`

使用数据子集计算梯度，适合超大规模问题。

**优点**:
- 内存占用极低
- 适合在线学习

**缺点**:
- 收敛速度慢
- 需要仔细调整步长

### 2. 对偶方法 / Dual Methods

#### 2.1 增广拉格朗日法 (Augmented Lagrangian Method, ALM)

**文件**: `gl_ALM_dual.py`

通过引入对偶变量求解问题：

$$
\min_x \max_s \frac{1}{2}\|Ax - b\|_2^2 + \langle s, x \rangle - \frac{\rho}{2}\|x\|^2 + I_{\|\cdot\|_{\infty,2} \leq \mu}(s)
$$

**优点**:
- 数值稳定
- 自动满足约束

**推荐参数**:
```python
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'rho': 1.0
}
```

#### 2.2 交替方向乘子法 (Alternating Direction Method of Multipliers, ADMM)

**文件**: `gl_ADMM_primal.py`, `gl_ADMM_dual.py`

将问题分解为两个易于求解的子问题：

$$
\begin{align}
x^{k+1} &= \arg\min_x \frac{1}{2}\|Ax - b\|_2^2 + \frac{\rho}{2}\|x - z^k + u^k\|^2 \\
z^{k+1} &= \text{prox}_{\mu/\rho \|\cdot\|_{1,2}}(x^{k+1} + u^k) \\
u^{k+1} &= u^k + x^{k+1} - z^{k+1}
\end{align}
$$

**优点**:
- 易于并行化
- 对参数不敏感
- 适合分布式计算

**推荐参数**:
```python
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'rho': 1.0,
    'tol_primal': 1e-6,
    'tol_dual': 1e-6
}
```

### 3. 商业求解器 / Commercial Solvers

#### 3.1 MOSEK

**文件**: `gl_mosek.py`, `gl_cvx_mosek.py`

使用二阶锥规划 (SOCP) 重构问题。

**优点**:
- 最快的求解速度
- 高精度解
- 数值稳定

**缺点**:
- 需要商业或学术许可证

#### 3.2 Gurobi

**文件**: `gl_gurobi.py`, `gl_cvx_gurobi.py`

使用二次规划 (QP) 重构问题。

**优点**:
- 快速求解
- 强大的优化能力

**缺点**:
- 需要商业或学术许可证

## 连续化策略 / Continuation Strategy

为了提高收敛速度和解的质量，大多数求解器使用连续化策略：

To improve convergence speed and solution quality, most solvers use a continuation strategy:

1. 从较大的 $\mu_0$ 开始
2. 求解当前 $\mu$ 下的子问题
3. 减小 $\mu$ (通常 $\mu_{k+1} = \beta \mu_k$, $\beta \in (0, 1)$)
4. 使用前一个解作为热启动
5. 重复直到 $\mu$ 接近目标值

## 步长策略 / Step Size Strategies

### 固定步长 (Fixed Step Size)

使用理论步长：$\alpha = 1/L$，其中 $L = \|A^T A\|_2$

### Barzilai-Borwein (BB) 步长

$$
\alpha^k = \frac{\langle s^k, s^k \rangle}{\langle s^k, y^k \rangle}
$$

其中 $s^k = x^k - x^{k-1}$, $y^k = g^k - g^{k-1}$

### 衰减步长 (Diminishing Step Size)

$$
\alpha^k = \frac{\alpha_0}{\sqrt{k}}
$$

## 线搜索 / Line Search

使用非单调 Grippo 准则：

$$
f(x^{k+1}) \leq \max_{0 \leq j \leq \min(k, M)} f(x^{k-j}) - \sigma \alpha^k \|\nabla f(x^k)\|^2
$$

其中 $M$ 是记忆长度，$\sigma$ 是下降充分性常数。

## 收敛性分析 / Convergence Analysis

| 算法 | 收敛率 | 理论保证 |
|------|--------|----------|
| GD | $O(1/k)$ | 局部收敛 |
| ProxGD | $O(1/k)$ | 全局收敛 |
| FProxGD | $O(1/k^2)$ | 全局收敛 |
| ADMM | $O(1/k)$ | 全局收敛 |
| ALM | 线性 | 局部二次收敛 |

## 选择合适的求解器 / Choosing the Right Solver

### 小规模问题 (n < 1000)
推荐使用商业求解器 (MOSEK/Gurobi)

### 中等规模问题 (1000 < n < 10000)
推荐使用 FProxGD 或 ADMM

### 大规模问题 (n > 10000)
推荐使用 FProxGD 或 SGD

### 需要高精度解
推荐使用 MOSEK 或 ALM

### 需要快速原型
推荐使用 ProxGD 或 FProxGD

## 参数调优指南 / Parameter Tuning Guide

### 连续化参数

- `mu_0`: 初始值应足够大，通常设为 $\mu_{\text{target}} \times 10$ 到 $100$
- `beta`: 衰减率，推荐 $0.05$ 到 $0.2$

### 迭代次数

- `max_iter_out`: 外层迭代，通常 $10$ 到 $30$
- `max_iter_in`: 内层迭代，通常 $50$ 到 $200$

### 步长策略

- 对于光滑问题：使用 BB 步长 + 线搜索
- 对于病态问题：使用固定步长
- 对于大规模问题：使用衰减步长

### 收敛阈值

- `tol`: 外层收敛阈值，推荐 $10^{-6}$ 到 $10^{-8}$
- `tol_in`: 内层收敛阈值，推荐 $10^{-6}$ 到 $10^{-8}$

## 参考文献 / References

1. Yuan, M., & Lin, Y. (2006). Model selection and estimation in regression with grouped variables. *Journal of the Royal Statistical Society: Series B*, 68(1), 49-67.

2. Beck, A., & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging Sciences*, 2(1), 183-202.

3. Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers. *Foundations and Trends in Machine Learning*, 3(1), 1-122.

4. Wright, S. J., Nowak, R. D., & Figueiredo, M. A. (2009). Sparse reconstruction by separable approximation. *IEEE Transactions on Signal Processing*, 57(7), 2479-2493.
