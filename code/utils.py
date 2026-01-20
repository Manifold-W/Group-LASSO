import logging
import numpy as np
import time
import os
import importlib
from pathlib import Path
ARTIFACT_ENV_VAR = "GL_ARTIFACT_ROOT"

logger = logging.getLogger("group_lasso")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


#以下几个函数用于管理输出文件的位置
def _artifact_root():
    env_path = os.environ.get(ARTIFACT_ENV_VAR)
    if env_path:
        base = Path(env_path).expanduser()
    else:
        base = Path(__file__).resolve().parent
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_artifact_dir(*parts):
    """Return/create a directory for logs/images under configurable root."""
    path = _artifact_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_artifact_file(*parts):
    """Return a file path under configurable root, ensuring parent exists."""
    path = _artifact_root().joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path





def generate_data(seed=97006855):
    np.random.seed(seed)
    n = 512
    m = 256
    A = np.random.randn(m, n)
    k = round(n * 0.1)
    l = 2
    p = np.random.permutation(n)[:k]
    u = np.zeros((n, l))
    u[p, :] = np.random.randn(k, l)
    b = A @ u
    mu = 1e-2
    x0 = np.random.randn(n, l)
    return x0, A, b, mu, u


def sparsity(x, tol=1e-5):
    # 计算矩阵 x 中非零行的比例
    non_zero_rows = np.sum(np.linalg.norm(x, axis=1) > tol)
    total_rows = x.shape[0]
    return non_zero_rows / total_rows

def calc_objective(x, A, b, mu_target) :
    # 计算 Group Lasso 目标函数值
    smooth = 0.5 * np.sum((A @ x - b)**2)
    nonsmooth = mu_target * np.sum(np.linalg.norm(x, axis=1))
    return smooth + nonsmooth

def group_soft_threshold(v, threshold):
    """
    Group Soft Thresholding Operator (Proximal Operator for Group Lasso)
    Solve: min_x 0.5 * ||x - v||^2 + threshold * ||x||_{1,2}
    """
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.maximum(0, 1 - threshold / (norms + 1e-12))
    return v * scale

def proj_l2_inf_ball(v, mu):
    """
    投影到 l_{inf, 2} 范数球 (Dual constraints)
    Constraint: ||s_i||_2 <= mu for each group i
    Operation: s_i = v_i * min(1, mu / ||v_i||_2)
    
    """
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.minimum(1.0, mu / (norms + 1e-12))
    return v * scale


def solve_with_continuation(inner_solver, x0, A, b, mu_target, opts):
    """
    我们使用连续化策略求解 Group Lasso 问题,需要一个统一的外层接口来调用不同的内层求解器.
    
    Args:
        inner_solver: 函数对象, 签名必须为 (x, A, b, mu, opts) -> (x_new, info)
                      负责在当前 mu 下求解子问题, 这里的info是一个字典, 包含迭代次数等信息
        x0, A, b: 问题数据
        mu_target: 最终的目标正则化系数 (题目给的 1e-2)
        opts: 参数字典,通知内层循环各种事宜,主要包括以下几类：
            1. 超参数,如当前的mu
            2. 步长调度策略, 应当实现为一个通用接口
            3. 停止准则, 如最大迭代次数, 误差阈值等if,同样应该实现为一个通用接口
            4. 日志记录准则,如是否打印到控制台
    """
    
    # --- 参数解析 ---
    max_iter_out = opts.get('max_iter_out', 50)
    max_iter_in = opts.get('max_iter_in', 100)
    method = opts.get('method', "gl_SGD_primal")  # 默认方法，用于特殊处理
    mu_0 = opts.get('mu_0', 1.0)
    beta = opts.get('beta', 0.5)
    verbose = opts.get('verbose', True)
    tol = opts.get('tol', 1e-6)

    
    opts["mu_target"] = mu_target  # 传递给内层求解器使用
    opts["sigma_mu"] = opts.get("sigma_mu", 1e-3)  # 连续化策略子问题sigma/mu

    # 初始化 out
    out = {
        'fvals': [],      
        'mu_hist': [],
        'iters_inner': 0,
        'fval': None
    }
    
    x = x0.copy()
    mu_k = mu_0
    
    # 使用标量变量记录上一轮的函数值，不依赖列表
    f_prev = float('inf') 
    f_curr = None
    for k in range(max_iter_out):
        out['mu_hist'].append(mu_k)
        
        # === 1. 内层求解 ===
        opts['sigma'] = mu_k * opts['sigma_mu']  # 根据当前 mu_k 调整平滑参数
        x, inner_info = inner_solver(x, A, b, mu_k, opts)
        
        out['iters_inner'] += inner_info.get('iter', 0)
        
        # === 2. 获取当前目标函数值 (用于收敛判断) ===
        # 优先复用内层计算过的结果 (如果内层开了记录)
        if 'inner_fvals' in inner_info and inner_info['inner_fvals']:
            # 如果内层记录了一串，我们把它们都加到外层记录里
            if verbose:
                out['fvals'].extend(inner_info['inner_fvals'])
            # 取最后一个作为当前状态
            f_curr = inner_info['inner_fvals'][-1]
        else:
            # 即使 verbose=False，也要算一次 f_curr 用于判断收敛
            # 这里的开销是 1 次矩阵乘法，相比内层的成百上千次，可以忽略不计
            f_curr = calc_objective(x, A, b, mu_target)
            if verbose:
                out['fvals'].append(f_curr)

        # === 4. 全局收敛判断===
        # 只有当正则化系数降到目标值时，才开始检查收敛
        if mu_k <= mu_target + 1e-9:
            if method == "gl_SGD_primal":
                opts["step_type"] = "diminishing"
                # 次梯度法mu下降到稳定值之后，强制切换为渐变步长，帮助收敛
            # 使用标量 f_curr 和 f_prev 进行对比，不再依赖 list 索引
            if k > 0 and abs(f_curr - f_prev) < tol:
                break
        
        # 更新历史值
        f_prev = f_curr



        mu_k = max(mu_target, mu_k * beta)
        # 也可以选择强制衰减：mu_k = max(mu_target, mu_k * beta)

    # === 6. 最终结果 ===
    out['fval'] = f_curr # 确保一定有值

    return x, out['iters_inner'], out

# 确保 calc_objective 可用
def calc_objective(x, A, b, mu):
    residual = A @ x - b
    return 0.5 * np.sum(residual**2) + mu * np.sum(np.linalg.norm(x, axis=1))
       



def BB_step_size(A, xk, xk_prev, gk, gk_prev, max_step, min_step):
    # Barzilai-Borwein 步长计算。这里采用的是第二类 BB 步长
    # 没有使用非单调线搜索
    sk = xk - xk_prev
    yk = gk - gk_prev
    if np.linalg.norm(yk) == 0:
        return 1.0  
    step_size = np.sum(sk * sk) / np.sum(sk * yk)
    step_size = np.clip(step_size, min_step, max_step)
    return step_size


def plot_convergence(fvals_map, out_file=None, log_scale=True, title=None, time_map=None):
    """Plot convergence curves from a dict of {name: fvals_list}.

    Args:
        fvals_map: dict mapping solver name to iterable of objective values.
        out_file: Path or str to save the figure. If None, does not save.
        log_scale: whether to use log scale on y-axis.
        title: optional plot title.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception:
        raise RuntimeError("matplotlib is required to plot convergence curves")

    plt.figure(figsize=(8, 6))
    any_plotted = False
    for name, fvals in fvals_map.items():
        try:
            arr = np.asarray(fvals)
        except Exception:
            continue
        if arr.size == 0:
            continue
        # If a time_map is provided and contains this solver, plot vs cumulative time
        if time_map and name in time_map and time_map[name] is not None:
            try:
                T = float(time_map[name])
                x = np.linspace(0.0, T, arr.size)
                plt.plot(x, arr, label=name)
            except Exception:
                plt.plot(arr, label=name)
        else:
            plt.plot(arr, label=name)
        any_plotted = True

    if not any_plotted:
        return None

    if log_scale:
        plt.yscale('log')
    if time_map:
        plt.xlabel('Cumulative time (s)')
    else:
        plt.xlabel('Iteration')
    plt.ylabel('Objective value')
    plt.grid(True, which='both', ls='--')
    if title:
        plt.title(title)
    plt.legend()

    if out_file is not None:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close()
        return str(out_path)
    else:
        try:
            plt.show()
        except Exception:
            pass
        return None

