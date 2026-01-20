import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt
# Group Lasso 
# min_{x, z} 0.5 * ||z||^2 + mu * ||x||_{1,2}
# s.t. Ax - z = b
#
# 增广拉格朗日函数:
# L = 0.5||z||^2 + mu||x||_{1,2} + u^T(Ax - z - b) + (rho/2)||Ax - z - b||^2
# Dec 21st: Done, 基于 z=Ax-b 分裂，固定 Rho，结合连续化策略。

def gl_ADMM_primal_inner(x_init, A, b, mu, opts):
    """
    ADMM 内层求解器 (Model Splitting z=Ax-b)
    """
    max_iter = opts.get('max_iter_in', 1000)
    tol = opts.get('tol_in', 1e-6)
    verbose = opts.get('verbose', True)
    mu_target = opts.get('mu_target', mu) # 兼容 continuation 接口
    
    # === 参数设置 ===
    rho = opts.get('rho', 1.0)  # 固定罚因子
    
    # 线性化步长安全系数 (tau > rho * ||A||^2)
    # 预计算 Lipschitz 常数 (L = ||A||^2)
    # 优先从 opts 获取以避免重复计算
    if 'L_const' in opts:
        L_const = opts['L_const']
    else:
        L_const = np.linalg.norm(A, 2) ** 2
        
    eta = opts.get('tau_eta', 1.01) 
    tau = eta * rho * L_const
    
    # === 变量初始化 ===
    x = x_init.copy()
    
    # z 初始化为 Ax - b (满足约束起点)
    z = A @ x - b
    
    # u 的维度是 (m, l)
    u = np.zeros_like(z) 
    
    info = {'iter': 0}
    if verbose:
        inner_fvals = []

    for k in range(max_iter):
        z_old = z.copy()
        
        # === 1. x-update (Linearized / Proximal Gradient) ===
        # 目标: min mu||x||_1,2 + (rho/2)||Ax - v||^2, where v = z + b - u/rho
        # 梯度: g = rho * A^T (Ax - v)
        # 更新: x = Prox(x - g/tau, mu/tau)
        
        v = z + b - u / rho
        grad = rho * (A.T @ (A @ x - v))
        
        x_temp = x - grad / tau
        # 注意: 使用当前阶段的 mu (mu_target 在 continuation 中会变化，但在 inner loop 固定)
        x = utils.group_soft_threshold(x_temp, mu / tau)
        
        # === 2. z-update (Exact Closed-form) ===
        # 目标: min 0.5||z||^2 + (rho/2)||z - (Ax - b + u/rho)||^2
        # 解: z = (rho / (1 + rho)) * w
        
        w = A @ x - b + u / rho
        z = (rho / (1.0 + rho)) * w
        
        # === 3. u-update ===
        # 约束残差: Ax - z - b
        resid = A @ x - z - b
        u = u + rho * resid
        
        # === 4. 收敛检查 & 日志 ===
        if verbose:
            curr_f = utils.calc_objective(x, A, b, mu_target)
            inner_fvals.append(curr_f)

        # 原始残差: ||Ax - z - b||
        norm_prim = np.linalg.norm(resid, 'fro')
        
        # 对偶残差: rho * A^T (z - z_old)
        # 对于 Ax - z = b 形式，对偶残差衡量 z 的变化对 x 的影响
        dual_res_vec = rho * (A.T @ (z - z_old))
        norm_dual = np.linalg.norm(dual_res_vec, 'fro')
        if norm_prim < tol and norm_dual < tol:
            info['iter'] = k + 1
            if verbose: info['inner_fvals'] = inner_fvals
            return x, info

    info['iter'] = max_iter
    if verbose: info['inner_fvals'] = inner_fvals
    
    return x, info


def gl_ADMM_primal(x0, A, b, mu, opts=None):
    """
    ADMM Primal Solver (Splitting z = Ax - b) with Continuation
    """
    if opts is None: opts = {}
    
    opts["method"] = "gl_ADMM_primal"
    
    # 预计算 L，避免在 inner loop 重复计算，提高 continuation 效率
    if 'L_const' not in opts:
        opts['L_const'] = np.linalg.norm(A, 2) ** 2

    if 'rho' not in opts: opts['rho'] = 1.0  # 线性化 ADMM 初始 rho 不宜过大
    if 'max_iter_in' not in opts: opts['max_iter_in'] = 1000
    if 'verbose' not in opts: opts['verbose'] = True
    
    x_sol, total_iters, out = utils.solve_with_continuation(
        gl_ADMM_primal_inner, x0, A, b, mu_target=mu, opts=opts
    )
    
    return x_sol, total_iters, out


if __name__ == "__main__":
    x0, A, b, mu, u_real = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u_real - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u_real, axis=1))

    opts = {
        # 连续化策略参数 (Continuation)
        'max_iter_out': 10,     # 外层 mu 衰减次数
        'mu_0': 100,            # 初始 mu
        'beta': 0.2,            # mu 衰减率
        
        # ADMM 参数
        'max_iter_in': 100,     # 内层最大迭代
        'rho': 1.0,             # 固定罚因子
        'tau_eta': 1.01,        # 线性化步长系数
        
        'verbose': True,
        'tol': 1e-7,            # 总体容忍度
        'tol_in': 1e-5          # 内层对偶容忍度
        
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_ADMM_primal(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    
    x_final_sparse = x_sol
    
    err_x = np.linalg.norm(x_sol - u_real, 'fro') if x_sol is not None else float('nan')
    spars_x = utils.sparsity(x_final_sparse) if x_sol is not None else float('nan')
    spars_u = utils.sparsity(u_real)
    norm_u = np.linalg.norm(u_real, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')

    log_dir = utils.get_artifact_dir('log', 'gl_ADMM_primal')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_ADMM_primal_results.json'

    results = {
        'CPU Time (s)': cpu_time,
        'Iterations': iter_num,
        'f(u)': f_real,
        'f(x)': fval,
        'f(x)-f(u)': err_f,
        '||x-u||_F': err_x,
        '||u||_F': norm_u,
        '||x||_F': norm_x,
        'Sparsity(u)': spars_u,
        'Sparsity(x)': spars_x,
        'Status': 'Converged' if iter_num < opts['max_iter_out'] * opts['max_iter_in'] else 'MaxIter',
    }

    print('-' * 60)
    print('****** Test Results: gl_ADMM_primal (Continuation) ******')
    print('-' * 60)
    print(f"{'Metric':<25} | Value")
    print('-' * 60)
    for key, value in results.items():
        if isinstance(value, float):
            if value == 0:
                formatted = '0.0000'
            elif abs(value) < 1e-2 or abs(value) > 1e4:
                formatted = f"{value:.4e}"
            else:
                formatted = f"{value:.4f}"
            print(f"{key:<25} | {formatted}")
        else:
            print(f"{key:<25} | {value}")
    print('-' * 60 + '\n')

    if out.get('fvals'):
        fvals = out['fvals']
        plt.figure()
        plt.plot(fvals)
        plt.xlabel('Iteration')
        plt.yscale('log')
        plt.ylabel('Objective Value')
        plt.title('Convergence of gl_ADMM_primal')
        plt.grid(True)
        plt.savefig(img_dir / 'gl_ADMM_primal_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)