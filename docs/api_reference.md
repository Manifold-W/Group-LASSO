# API Reference

## Core Functions

### utils.py

#### `generate_data(seed=97006855)`

生成测试数据 / Generate test data

**Parameters:**
- `seed` (int): 随机种子 / Random seed

**Returns:**
- `x0` (ndarray): 初始点，形状 (n, l)
- `A` (ndarray): 观测矩阵，形状 (m, n)
- `b` (ndarray): 观测向量，形状 (m, l)
- `mu` (float): 正则化参数
- `u` (ndarray): 真实解，形状 (n, l)

**Example:**
```python
x0, A, b, mu, u_true = generate_data(seed=42)
```

---

#### `calc_objective(x, A, b, mu_target)`

计算目标函数值 / Calculate objective function value

**Parameters:**
- `x` (ndarray): 当前解
- `A` (ndarray): 观测矩阵
- `b` (ndarray): 观测向量
- `mu_target` (float): 正则化参数

**Returns:**
- `obj` (float): 目标函数值

**Example:**
```python
obj = calc_objective(x, A, b, mu)
```

---

#### `sparsity(x, tol=1e-5)`

计算稀疏度 / Calculate sparsity

**Parameters:**
- `x` (ndarray): 输入矩阵
- `tol` (float): 阈值

**Returns:**
- `sparsity` (float): 非零行的比例

**Example:**
```python
sparse_ratio = sparsity(x)
```

---

#### `group_soft_threshold(v, threshold)`

Group Soft Thresholding 算子 / Group Soft Thresholding Operator

**Parameters:**
- `v` (ndarray): 输入向量
- `threshold` (float): 阈值参数

**Returns:**
- `result` (ndarray): 阈值化后的结果

**Example:**
```python
x_thresh = group_soft_threshold(v, mu * alpha)
```

---

#### `proj_l2_inf_ball(v, mu)`

投影到 $\ell_{\infty,2}$ 球 / Project to $\ell_{\infty,2}$ ball

**Parameters:**
- `v` (ndarray): 输入向量
- `mu` (float): 球半径

**Returns:**
- `result` (ndarray): 投影后的结果

**Example:**
```python
s_proj = proj_l2_inf_ball(s, mu)
```

---

## Solver Interface

所有求解器遵循统一的接口 / All solvers follow a unified interface:

```python
def solver_name(x0, A, b, mu, opts):
    """
    Solve Group LASSO problem
    
    Parameters
    ----------
    x0 : ndarray, shape (n, l)
        Initial point
    A : ndarray, shape (m, n)
        Observation matrix
    b : ndarray, shape (m, l)
        Observation vector
    mu : float
        Regularization parameter (target value)
    opts : dict
        Solver options
        
    Returns
    -------
    x : ndarray, shape (n, l)
        Solution
    iters : int
        Total number of iterations
    info : dict
        Additional information
    """
    pass
```

### Common Options

所有求解器支持的通用选项 / Common options supported by all solvers:

```python
opts = {
    # Continuation strategy
    'max_iter_out': 10,      # Maximum outer iterations
    'mu_0': 10.0,            # Initial regularization parameter
    'beta': 0.05,            # Decay rate for mu
    'tol': 1e-6,             # Outer convergence tolerance
    
    # Inner solver
    'max_iter_in': 100,      # Maximum inner iterations
    'tol_in': 1e-6,          # Inner convergence tolerance
    
    # Step size
    'step_type': 'bb',       # 'fixed', 'bb', 'diminishing'
    'alpha0': None,          # Initial step size (None = auto)
    'max_step': 1.0,         # Maximum step size
    'min_step': 1e-6,        # Minimum step size
    
    # Line search (if supported)
    'linesearch': True,      # Use line search
    'ls_sigma': 1e-4,        # Sufficient decrease constant
    'ls_decay': 0.5,         # Backtracking decay rate
    'Back_M': 5,             # Memory length for Grippo criterion
    
    # Logging
    'verbose': False,        # Print iteration info
    'mu_target': mu,         # Target regularization parameter
    'method': 'solver_name'  # Solver name for logging
}
```

### Solver-Specific Options

#### GD Primal

```python
opts = {
    'sigma_mu': 1e-3,  # Smoothing parameter ratio
    ...
}
```

#### ADMM

```python
opts = {
    'rho': 1.0,              # Penalty parameter
    'tol_primal': 1e-6,      # Primal residual tolerance
    'tol_dual': 1e-6,        # Dual residual tolerance
    'mu_factor': 10.0,       # Residual imbalance tolerance
    'tau_in': 2.0,           # Penalty increase rate
    'tau_out': 2.0,          # Penalty decrease rate
    'check_period': 10,      # Check penalty every N iterations
    ...
}
```

#### ALM

```python
opts = {
    'rho': 1.0,  # Fixed penalty parameter
    ...
}
```

---

## Return Values

### Solution (`x`)

形状为 `(n, l)` 的 numpy 数组，表示最优解 / 
NumPy array of shape `(n, l)` representing the optimal solution

### Iterations (`iters`)

整数，表示总迭代次数（外层迭代数） /
Integer representing total number of iterations (outer iterations)

### Info Dictionary (`info`)

```python
info = {
    'fval': 0.123456,          # Final objective value
    'iter': 10,                # Total iterations
    'mu_hist': [10, 0.5, ...], # History of mu values
    'inner_fvals': [...],      # Inner iteration objective values (if verbose)
    'x_hist': [...],           # History of solutions (if verbose)
    'time': 1.23,              # Elapsed time (if measured)
}
```

---

## Example Usage

### Basic Usage

```python
from utils import generate_data
from gl_ProxGD_primal import gl_ProxGD_primal

# Generate data
x0, A, b, mu, u_true = generate_data()

# Configure solver
opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50,
    'verbose': False
}

# Solve
x, iters, info = gl_ProxGD_primal(x0, A, b, mu, opts)

print(f"Solved in {iters} iterations")
print(f"Objective: {info['fval']:.6f}")
```

### Comparing Solvers

```python
from gl_ProxGD_primal import gl_ProxGD_primal
from gl_FProxGD_primal import gl_FProxGD_primal

# Generate data
x0, A, b, mu, u_true = generate_data()

# Solve with ProxGD
x1, iter1, info1 = gl_ProxGD_primal(x0.copy(), A, b, mu, opts)

# Solve with FProxGD
x2, iter2, info2 = gl_FProxGD_primal(x0.copy(), A, b, mu, opts)

# Compare
print(f"ProxGD:  {iter1} iters, obj={info1['fval']:.6f}")
print(f"FProxGD: {iter2} iters, obj={info2['fval']:.6f}")
```

### Custom Configuration

```python
# Custom options for specific problem
custom_opts = {
    'max_iter_out': 20,
    'mu_0': 100.0,
    'beta': 0.1,
    'max_iter_in': 200,
    'step_type': 'bb',
    'linesearch': True,
    'Back_M': 10,
    'ls_sigma': 1e-3,
    'tol': 1e-8,
    'tol_in': 1e-8,
    'verbose': True
}

x, iters, info = gl_ProxGD_primal(x0, A, b, mu, custom_opts)
```

---

## Configuration File

### solvers.json Structure

```json
{
  "data": {
    "seed": 97006855
  },
  "solvers": [
    {
      "name": "solver_display_name",
      "module": "module_name",
      "function": "function_name",
      "requires_cvx": false,
      "enabled": true,
      "opts": {
        // Solver-specific options
      }
    }
  ]
}
```

### Example Configuration

```json
{
  "name": "gl_ProxGD_primal",
  "module": "gl_ProxGD_primal",
  "function": "gl_ProxGD_primal",
  "enabled": true,
  "opts": {
    "max_iter_out": 10,
    "mu_0": 10,
    "beta": 0.05,
    "max_iter_in": 50,
    "step_type": "bb",
    "linesearch": true,
    "verbose": false
  }
}
```

---

## Logging and Output

### Log Directory Structure

```
code/log/
├── solver_name/
│   ├── solver_name_results.json
│   ├── solver_name_solution.npz
│   └── solver_name_ground_truth.npz
```

### Results JSON Format

```json
{
  "status": "OK",
  "time": 1.234,
  "iters": 100,
  "fval": 0.123456,
  "f_gap": 1.23e-08,
  "x_gap": 2.34e-08,
  "x_norm": 12.34,
  "sparsity": 0.15,
  "f_err": 1e-10,
  "x_err": 1e-09,
  "raw": {
    "fval": 0.123456,
    "iter": 100,
    "mu_hist": [10, 0.5, 0.025, 0.001]
  }
}
```

---

## Error Handling

### Common Errors

1. **Convergence Issues**
   ```python
   # If solver doesn't converge, try:
   opts['max_iter_out'] *= 2
   opts['max_iter_in'] *= 2
   opts['tol'] *= 10
   ```

2. **Numerical Instability**
   ```python
   # Adjust step size strategy
   opts['step_type'] = 'fixed'
   opts['linesearch'] = True
   ```

3. **Memory Issues**
   ```python
   # Disable verbose logging
   opts['verbose'] = False
   ```

### Status Codes

- `"OK"`: Successful completion
- `"CRASHED"`: Solver crashed with exception
- `"MAX_ITER"`: Maximum iterations reached
- `"STAGNATED"`: Progress stalled
