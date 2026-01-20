import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt


def get_smoothed_obj(residual, x, sigma, mu):
    """
    辅助函数：计算平滑化后的目标函数值 f_sigma(x) 用于线搜索判据
    f_sigma(x) = 0.5*||Ax-b||^2 + mu * h_sigma(x)
    """
    # 1. 数据拟合项
    f_data = 0.5 * np.sum(residual**2)
    
    # 2. 平滑正则项 (Huber-like)
    norms = np.linalg.norm(x, axis=1)
    
    # h(x) = ||x||^2 / (2sigma)  if ||x|| <= sigma
    #      = ||x|| - sigma/2     if ||x|| > sigma
    mask_small = (norms <= sigma)
    mask_large = ~mask_small
    
    h_val = 0.0
    # 避免空数组警告
    if np.any(mask_small):
        h_val += np.sum(norms[mask_small]**2) / (2 * sigma)
    if np.any(mask_large):
        h_val += np.sum(norms[mask_large] - sigma / 2.0)
    
    return f_data + mu * h_val

def get_smoothed_gradient(x, sigma):
    """
    计算平滑化后的正则项梯度 (Nesterov Smoothing / Huber Approximation)
    这里采用的是Huber平滑,对x的每一行使用.
    h_sigma(x) = ||x||^2 / (2*sigma)  if ||x|| <= sigma
               = ||x|| - sigma / 2    if ||x|| > sigma
    
    Grad:
         x / sigma      if ||x|| <= sigma
         x / ||x||      if ||x|| > sigma
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    scale_factors = np.zeros_like(norms)
    mask_small = (norms <= sigma)
    scale_factors[mask_small] = 1.0 / sigma
    mask_large = ~mask_small
    # 注意：这里 norms[mask_large] 肯定大于 sigma > 0，所以除法是安全的
    if np.any(mask_large):
        scale_factors[mask_large] = 1.0 / norms[mask_large]
    grad = x * scale_factors
    return grad

def gl_GD_inner(x_init, A, b, mu, opts):
    """光滑化梯度法的误差可分解为两部分:Optimization error & Approximation error
    需要n*sigma与epsilon处于可比的量级,epsilon能达到10^-5就可以了.
    光滑化之后的函数Lipschitz常数为 ||A||_2^2 + n* mu / sigma, 
    我们要求mu/sigma在连续化策略中保持一个常值.
    
    """

    max_iter = opts.get('max_iter_in', 1000) 
    tol_in = opts.get('tol_in', 1e-6) # 内层收敛阈值
    
    step_type = opts.get('step_type', 'fixed') # GD 通常用 fixed 或 bb
    alpha_0 = opts.get('alpha0', 0.001)   # 初始步长
    sigma = opts.get('sigma', 1e-3)       # 平滑参数 [关键]
    verbose = opts.get('verbose', True)
    mu_target = opts.get('mu_target', mu)
    
    # BB 步长参数
    max_step_bb = opts.get('max_step', 1.0)
    min_step_bb = opts.get('min_step', 1e-8)
    
    # 线搜索配置
    use_linesearch = opts.get('linesearch', False) # 开关
    M = opts.get('Back_M', 10)                      # Grippo 记忆长度
    ls_sigma = opts.get('ls_sigma', 1e-4)          # 下降充分性常数
    ls_rho = opts.get('ls_decay', 0.5)             # 回溯衰减率

    m, n = A.shape
    x = x_init.copy()
    
    info = {'iter': 0}
    if verbose:
        inner_fvals = []
        
    x_prev = None
    g_prev = None
    
    # 如果开启线搜索，需要初始化历史队列
    f_history = []
    if use_linesearch:
        # 计算初始残差和平滑目标函数
        # 注意：这里必须是平滑后的目标函数
        res_init = A @ x - b
        f_init = get_smoothed_obj(res_init, x, sigma, mu)
        f_history = [f_init]
    
    # 如果没开线搜索但需要梯度，residual 会在循环开始计算
    # 为了一致性，我们在循环内复用 residual
    
    for k in range(max_iter):
        
        # 1. 计算残差和梯度
        # 如果是线搜索的第一步或者刚更新完，residual 需要是最新的
        # 我们统一在更新 x 后更新 residual，或者在循环头计算
        # 这里选择在循环头计算（如果是线搜索接受了 x_new，其实可以复用 res_new，优化点）
        residual = A @ x - b
        grad_data = A.T @ residual
        
        if verbose:
            # 记录原始(非平滑)目标函数值，以便观察真实收敛情况
            curr_f = utils.calc_objective(x, A, b, mu_target)
            inner_fvals.append(curr_f)
            
        grad_reg = get_smoothed_gradient(x, sigma)
        g_k = grad_data + mu * grad_reg
        
        # 2. 步长调度
        step_size = alpha_0
        
        if step_type == 'diminishing':
            step_size = alpha_0 / np.sqrt(k + 1)
            
        elif step_type == 'fixed':
            step_size = alpha_0
            
        elif step_type == 'bb':
            if k > 0 and x_prev is not None:
                step_size = utils.BB_step_size(A, x, x_prev, g_k, g_prev, max_step_bb, min_step_bb)
            else:
                step_size = alpha_0

        # 记录旧值供 BB 使用
        x_prev = x.copy()
        g_prev = g_k.copy()
        
        # 3. 变量更新 (Grippo 线搜索 或 直接更新)
        x_new = None
        
        if use_linesearch:
            # === Grippo 非单调线搜索 ===
            g_norm_sq = np.sum(g_k**2)
            f_ref = max(f_history) # 过去 M 步的最大值
            
            for _ in range(10): # 最大回溯次数
                update_delta = step_size * g_k
                x_try = x - update_delta
                
                # 计算新的残差和平滑目标函数值
                res_try = A @ x_try - b
                f_try = get_smoothed_obj(res_try, x_try, sigma, mu)
                
                # Grippo 准则: f(x_new) <= max(f_hist) - c * alpha * ||g||^2
                if f_try <= f_ref - ls_sigma * step_size * g_norm_sq:
                    # 接受
                    x_new = x_try
                    # 更新历史队列
                    f_history.append(f_try)
                    if len(f_history) > M:
                        f_history.pop(0)
                    break
                else:
                    # 拒绝，衰减步长
                    step_size *= ls_rho
            
            # 如果回溯 10 次还不行，强制更新 (保底)
            if x_new is None:
                update_delta = step_size * g_k
                x_new = x - update_delta
                # 即使强制更新也要维护 history，防止后续比较出错
                res_new = A @ x_new - b
                f_force = get_smoothed_obj(res_new, x_new, sigma, mu)
                f_history.append(f_force)
                if len(f_history) > M:
                    f_history.pop(0)
        else:
            # === 直接更新 (无视下降) ===
            update_delta = step_size * g_k
            x_new = x - update_delta
        
        # 4. 收敛性检查,基于变量更新量
        diff_norm = np.linalg.norm(x_new - x, 'fro')
        
        if diff_norm < tol_in or diff_norm / (1 + np.linalg.norm(x, 'fro')) < tol_in:
            info['iter'] = k + 1
            if verbose:
                info['inner_fvals'] = inner_fvals
            return x_new, info
        #提前收敛退出
            
        x = x_new
        
    info['iter'] = max_iter
    if verbose:
        info['inner_fvals'] = inner_fvals
    #达到最大迭代次数退出
    return x, info

def gl_GD_primal(x0, A, b, mu, opts=None):
    """
    Gradient Descent for Smoothed Primal Problem
    """
    if opts is None: opts = {}
    
    # 默认参数设置
    opts["method"] = "gl_GD_primal"
    if opts.get('step_type') is None:
        opts['step_type'] = 'fixed'
    if opts.get('sigma') is None:
        opts['sigma'] = 1e-3
    if opts.get('alpha0') is None:
        opts['alpha0'] = 1e-4 
    
    if 'max_iter_in' not in opts:
        opts['max_iter_in'] = 1000
    if 'verbose' not in opts:
        opts['verbose'] = True
    x_sol, total_iters, out = utils.solve_with_continuation(
        gl_GD_inner, x0, A, b, mu_target=mu, opts=opts
    )
    
    return x_sol, total_iters, out


if __name__ == "__main__":
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))
    


    opts = {
        'max_iter_out': 10,     # 外层最大迭代
        'mu_0': 100,           # 初始 mu
        'beta': 0.1,            # mu 衰减率
        'max_iter_in':200,      # 内层最大迭代

        'step_type': 'bb',      # 
        'alpha0': 0.001, # 初始步长,如果用fixed步长的话
        'sigma_mu':1e-3,    # 连续化策略子问题sigma/mu 
        
        'linesearch': True,
        'Back_M': 5,
        
        'verbose': True,
        'max_step': 1.0,
        'min_step': 1e-6,
        'method' : 'gl_GD_primal',
        'tol': 1e-8,
        'tol_in': 1e-8,
        'ls_sigma': 1e-3,
        'ls_decay': 0.5
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_GD_primal(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    
    x_final_sparse = x_sol.copy()

    
    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    spars_x = utils.sparsity(x_final_sparse) if x_sol is not None else float('nan')
  
    spars_u = utils.sparsity(u)
    
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')
    
    log_dir = utils.get_artifact_dir('log', 'gl_GD_primal')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_GD_primal_results.json'
    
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
    print('****** Test Results: gl_GD_primal ******')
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
        plt.title('Convergence of gl_GD_primal')
        plt.grid(True)
        plt.savefig(img_dir / 'gl_GD_primal_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)