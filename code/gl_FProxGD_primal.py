import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt

# FISTA 通常配合固定步长(需<1/L)或回溯线搜索(非单调，基于二次上界),BB 步长在 FISTA 中不常用，
# 因此这里主要支持 'fixed' + 'linesearch'

def gl_FProxGD_inner(x_init, A, b, mu, opts):
    """
    FISTA求解器 (简化动量版)
    迭代格式:
        1. beta_k = k / (k + 3)  
        2. y_k = x_k + beta_k * (x_k - x_{k-1})
        3. x_{k+1} = Prox_{alpha * mu} (y_k - alpha * grad_f(y_k))
    """

    max_iter = opts.get('max_iter_in', 1000) 
    tol_in = opts.get('tol_in', 1e-6)
    
    alpha_0 = opts.get('alpha0', 0.001)   
    verbose = opts.get('verbose', True)
    mu_target = opts.get('mu_target', mu)
    
    # 线搜索配置 (Standard FISTA Backtracking)
    use_linesearch = opts.get('linesearch', False)
    ls_rho = opts.get('ls_decay', 0.5)

    # === 初始化 FISTA 变量 ===
    x = x_init.copy()
    y = x.copy() # 外推点 (Extrapolation point)
    
    info = {'iter': 0}
    if verbose:
        inner_fvals = []
        
    # 记录上一步的 x，用于计算动量
    # 注意：第一步动量通常为 0，因为 x_{-1} = x_0
    
    # 当前步长
    step_size = alpha_0 
    
    for k in range(max_iter):
        
        # 1. 在外推点 y 处计算梯度! (这是 FISTA 的关键)
        res_y = A @ y - b
        grad_y = A.T @ res_y
        f_smooth_y = 0.5 * np.sum(res_y**2) # 用于线搜索判据
        
        if verbose:
            # 记录当前 x (不是 y) 的目标函数值
            curr_f = utils.calc_objective(x, A, b, mu_target)
            inner_fvals.append(curr_f)
        
        # 2. 变量更新 (带回溯线搜索 或 直接更新)
        x_new = None
        
        if use_linesearch:
            # === FISTA Backtracking Line Search ===
            for _ in range(10): 
                # 试探步：基于 y 走梯度下降
                x_mid = y - step_size * grad_y
                x_try = utils.group_soft_threshold(x_mid, step_size * mu)
                
                # 准备检查条件
                diff = x_try - y
                diff_norm_sq = np.sum(diff**2)
                
                # 计算新的光滑部分值 f(x_try)
                res_try = A @ x_try - b
                f_smooth_try = 0.5 * np.sum(res_try**2)
                
                # 二次上界条件 (Quadratic Upper Bound)
                quad_upper_bound = f_smooth_y + np.sum(grad_y * diff) + (0.5 / step_size) * diff_norm_sq
                
                if f_smooth_try <= quad_upper_bound + 1e-10:
                    x_new = x_try
                    break
                else:
                    step_size *= ls_rho
            else:
                # 失败兜底
                x_mid = y - step_size * grad_y
                x_new = utils.group_soft_threshold(x_mid, step_size * mu)

        else:
            # === 直接更新 (Standard Step) ===
            x_mid = y - step_size * grad_y
            x_new = utils.group_soft_threshold(x_mid, step_size * mu)
        
        # 3. 动量更新 (Simplified Nesterov Acceleration)
        # k 从 0 开始，所以第一步 beta=0，y=x_new (重置)，符合逻辑
        beta = k / (k + 3.0)
        
        # y_{k+1} = x_{k+1} + beta * (x_{k+1} - x_k)
        y_new = x_new + beta * (x_new - x)
        
        # 4. 收敛性检查 (基于 x 的变化)
        diff_norm = np.linalg.norm(x_new - x, 'fro')
        
        if diff_norm < tol_in or diff_norm / (1 + np.linalg.norm(x, 'fro')) < tol_in:
            info['iter'] = k + 1
            if verbose: info['inner_fvals'] = inner_fvals
            return x_new, info
        
        # 5. 更新状态
        x = x_new
        y = y_new
        
    info['iter'] = max_iter
    if verbose: info['inner_fvals'] = inner_fvals
    
    return x, info

def gl_FProxGD_primal(x0, A, b, mu, opts=None):
    """
    Fast Proximal Gradient Descent (FISTA) for Group Lasso
    """
    if opts is None: opts = {}
    
    opts["method"] = "gl_FProxGD_primal"
    
    L_const = np.linalg.norm(A.T @ A, 2)
    alpha_theory = 1.0 / L_const
    
    
    # FISTA 默认使用 fixed + linesearch，不需要 BB
    if 'step_type' not in opts: opts['step_type'] = 'fixed' 
    if 'alpha0' not in opts or opts['alpha0'] is None: opts['alpha0'] = alpha_theory
    
    if 'max_iter_in' not in opts: opts['max_iter_in'] = 1000
    if 'verbose' not in opts: opts['verbose'] = True

    x_sol, total_iters, out = utils.solve_with_continuation(
        gl_FProxGD_inner, x0, A, b, mu_target=mu, opts=opts
    )
    
    return x_sol, total_iters, out

if __name__ == "__main__":
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))


    opts = {
        'max_iter_out': 10,
        'mu_0': 100,
        'beta': 0.1,
        'max_iter_in':50,

        # FISTA 配置
        'step_type': 'fixed',   # 配合线搜索
        'alpha0': None, # 初始步长
        
        'linesearch': True,     # 开启回溯线搜索保证稳定性
        'method ': 'gl_FProxGD_primal',
        'Back_M': 5,

        'ls_decay': 0.5,
        
        'verbose': True,
        'tol': 1e-8,
        'tol_in': 1e-8
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_FProxGD_primal(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    
    # FISTA 也是 Proximal 方法，解是稀疏的
    x_final_sparse = x_sol 
    
    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    spars_x = utils.sparsity(x_final_sparse) if x_sol is not None else float('nan')
    spars_u = utils.sparsity(u)
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')

    log_dir = utils.get_artifact_dir('log', 'gl_FProxGD_primal')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_FProxGD_primal_results.json'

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
    print('****** Test Results: gl_FProxGD_primal (FISTA) ******')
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
        plt.title('Convergence of gl_FProxGD_primal')
        plt.grid(True)
        plt.savefig(img_dir / 'gl_FProxGD_primal_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)