
import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt


def gl_ProxGD_inner(x_init, A, b, mu, opts):
    """
    ISTA求解器
    
    Update Rule:
        x_{k+1} = Prox_{alpha * mu} (x_k - alpha * grad_f(x_k))
    """

    max_iter = opts.get('max_iter_in', 1000) 
    tol_in = opts.get('tol_in', 1e-6)
    
    step_type = opts.get('step_type', 'fixed') # 'fixed', 'bb'
    L_const = np.linalg.norm(A.T @ A, 2)
    alpha_theory = 1.0 / L_const
    alpha_cfg = opts.get('alpha0')
    alpha_0 = alpha_theory if alpha_cfg is None else alpha_cfg
    verbose = opts.get('verbose', True)
    mu_target = opts.get('mu_target', mu)
    
    # BB 步长参数
    max_step_bb = opts.get('max_step', 1.0)
    min_step_bb = opts.get('min_step', 1e-8)
    
    # 线搜索配置
    use_linesearch = opts.get('linesearch', False)
    M = opts.get('Back_M', 10)
    ls_sigma = opts.get('ls_sigma', 1e-4)
    ls_rho = opts.get('ls_decay', 0.5)

    x = x_init.copy()
    
    info = {'iter': 0}
    if verbose:
        inner_fvals = []
        
    x_prev = None
    g_prev = None
    # 这里的 g_prev 指的是光滑部分 f(x) 的梯度
    # 初始化历史队列 (用于 Grippo 线搜索)
    f_history = []
    residual = A @ x - b
    
    if use_linesearch:
        f_init = utils.calc_objective(x, A, b, mu)
        f_history = [f_init]
    
    for k in range(max_iter):
        
        grad_smooth = A.T @ residual
        
        if verbose:
            curr_f = utils.calc_objective(x, A, b, mu_target)
            inner_fvals.append(curr_f)
 
        step_size = alpha_0
        
        if step_type == 'diminishing':
             step_size = alpha_0 / np.sqrt(k + 1)
        elif step_type == 'fixed':
            step_size = alpha_0
        elif step_type == 'bb':
            # ProxGD 的 BB 步长通常基于光滑部分的梯度变化
            if k > 0 and x_prev is not None:
                step_size = utils.BB_step_size(A, x, x_prev, grad_smooth, g_prev, max_step_bb, min_step_bb)
            else:
                step_size = alpha_0

        x_prev = x.copy()
        g_prev = grad_smooth.copy()
        x_new = None
        
        if use_linesearch:
            # === Grippo 非单调线搜索 ===
            f_ref = max(f_history)# 参考函数值，取一段时间内历史最大值
            
            for _ in range(10): # 回溯循环
                # 试探步
                x_mid = x - step_size * grad_smooth
                x_try = utils.group_soft_threshold(x_mid, step_size * mu)
                
                # 计算全目标函数值
                f_try = utils.calc_objective(x_try, A, b, mu)
                
                # 检查下降条件,BB搭配Grippo线搜索效果很好，我们没有使用二次上界条件
                norm_sq_diff = np.sum((x_try - x)**2)
                descent_term = (ls_sigma / (step_size + 1e-16)) * norm_sq_diff
                
                if f_try <= f_ref - descent_term:

                    x_new = x_try
                    f_history.append(f_try)
                    if len(f_history) > M: f_history.pop(0)
                    break 
                else:
                    step_size *= ls_rho
            else:
                # 重新计算最后一次尝试的 x_new (其实就是最后一次 x_try，但为了逻辑严谨重算一遍)
                x_mid = x - step_size * grad_smooth
                x_new = utils.group_soft_threshold(x_mid, step_size * mu)
                
                # 强制更新也要维护历史，防止下一步 Grippo 报错
                f_force = utils.calc_objective(x_new, A, b, mu)
                f_history.append(f_force)
                if len(f_history) > M: f_history.pop(0)
                

        else:
            x_mid = x - step_size * grad_smooth
            x_new = utils.group_soft_threshold(x_mid, step_size * mu)
        residual = A @ x_new - b

        # 对于 ProxGD，通常检查 Fixed Point Residual: ||x - Prox(x - g)|| 或简单地 ||x_new - x||
        diff_norm = np.linalg.norm(x_new - x, 'fro')
        
        if diff_norm < tol_in * mu/mu_target or diff_norm / (1 + np.linalg.norm(x, 'fro')) < tol_in*mu/mu_target:
            info['iter'] = k + 1
            if verbose: info['inner_fvals'] = inner_fvals
            return x_new, info
            
        x = x_new
        
    info['iter'] = max_iter
    if verbose: info['inner_fvals'] = inner_fvals
    
    return x, info

def gl_ProxGD_primal(x0, A, b, mu, opts=None):
    """
    Proximal Gradient Descent (ISTA) for Group Lasso
    """
    if opts is None: opts = {}
    
    opts["method"] = "gl_ProxGD_primal"
    if opts.get('step_type') is None:
        opts['step_type'] = 'bb' # ProxGD 用 BB 效果很好 
    if opts.get('alpha0') is None:
        opts['alpha0'] = 1e-3
    
    if 'max_iter_in' not in opts: opts['max_iter_in'] = 1000
    if 'verbose' not in opts: opts['verbose'] = True

    x_sol, total_iters, out = utils.solve_with_continuation(
        gl_ProxGD_inner, x0, A, b, mu_target=mu, opts=opts
    )
    
    return x_sol, total_iters, out

if __name__ == "__main__":
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))
    
    # 理论步长：1/L, L = ||A^T A||
    L_const = np.linalg.norm(A.T @ A, 2)
    alpha_theory = 1.0 / L_const
    #print(f"Theoretical Step Size (1/L): {alpha_theory:.4e}")

    opts = {
        'max_iter_out': 10,
        'mu_0': 10,
        'beta': 0.05,
        'max_iter_in': 50,

        'step_type': 'bb',      
        'alpha0': alpha_theory, 
        
        'linesearch': True,    
        'Back_M': 5,
        "ls_sigma": 1e-4,
        "ls_decay": 0.5,
        'method': 'gl_ProxGD_primal',

        
        'verbose': True,
        'max_step': 1.0, 
        'min_step': 1e-8,
        'tol': 1e-7,
        'tol_in': 1e-6
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_ProxGD_primal(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    x_final_sparse = x_sol

    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    spars_x = utils.sparsity(x_final_sparse) if x_sol is not None else float('nan')
    spars_u = utils.sparsity(u)
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')

    log_dir = utils.get_artifact_dir('log', 'gl_ProxGD_primal')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_ProxGD_primal_results.json'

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
    print('****** Test Results: gl_ProxGD_primal ******')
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
        plt.title('Convergence of gl_ProxGD_primal')
        plt.grid(True)
        plt.savefig(img_dir / 'gl_ProxGD_primal_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)