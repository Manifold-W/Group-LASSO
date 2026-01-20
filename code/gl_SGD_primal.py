
#使用次梯度法求解Group Lasso问题, 并采用连续化技术。
import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt

import numpy as np
import utils 

def gl_SGD_inner(x_init, A, b, mu, opts):
    """
    支持 diminishing, fixed, bb 步长策略及内层收敛检查
    """

    max_iter = opts.get('max_iter_in', 1000) 
    tol_in = opts.get('tol_in', 1e-6) # 内层收敛阈值
    
    step_type = opts.get('step_type', 'fixed') # 'diminishing' | 'fixed' | 'bb'
    gram_norm = np.linalg.norm(A.T @ A, 2)
    alpha_cfg = opts.get('alpha0')
    alpha_0 = (1.0 / gram_norm) if alpha_cfg is None else alpha_cfg   # 初始步长

    verbose= opts.get('verbose', True)
    mu_target = opts.get('mu_target', mu)

    # BB 步长参数
    max_step_bb = opts.get('max_step', 1.0)
    min_step_bb = opts.get('min_step', 1e-6)

    m, n = A.shape
    x = x_init.copy()
    
    # 初始化 info 字典
    info = {'iter': 0}
    if verbose:
        inner_fvals = []
    
    # BB 策略需要的历史变量
    x_prev = None
    g_prev = None
    
    # --- 内层迭代 ---
    for k in range(max_iter):
        
        # 1. 计算梯度
        residual = A @ x - b
        norm_x = np.linalg.norm(x, axis=1, keepdims=True)
        
        if verbose:
            # f = 0.5 * ||residual||^2 + mu * ||norm_x||_1
            curr_f = utils.calc_objective(x, A, b, mu_target)
            inner_fvals.append(curr_f)

        grad_smooth = A.T @ residual
        
        with np.errstate(divide='ignore', invalid='ignore'):
            sub_g_reg = x / norm_x
        sub_g_reg[norm_x.ravel() <= 1e-9] = 0.0
        
        g_k = grad_smooth + mu * sub_g_reg
        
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

            x_prev = x.copy()
            g_prev = g_k.copy()
            #注意在速度评测模式下，只有在BB步长才会计算历史变量，
            #其余步长策略不需要保存历史变量，节省矩阵乘法开销
        
        # 3. 更新变量
        update_delta = step_size * g_k
        x_new = x - update_delta
        
        # 4. 收敛性检查
        diff_norm = np.linalg.norm(update_delta, 'fro')
        
        if diff_norm < tol_in or diff_norm / (1 + np.linalg.norm(x, 'fro')) < tol_in:
            info['iter'] = k + 1
            return x_new, info
            
        x = x_new
        
    info['iter'] = max_iter
    if verbose:
        info['inner_fvals'] = inner_fvals  # 仅在 verbose 模式下记录
    return x, info

def gl_SGD_primal(x0, A, b, mu, opts=None):

    if opts is None: opts = {}
    
    # 设置 SGD 特有的默认参数
    # 如果用户没有指定，默认使用 diminishing 步长
    if opts.get('step_type') is None:
        opts['step_type'] = 'diminishing'
    if 'max_iter_in' not in opts:
        opts['max_iter_in'] = 1000
    if 'verbose' not in opts:
        opts['verbose'] = True

    # 调用通用连续化策略框架
    # utils.solve_with_continuation 会负责管理 mu 的衰减和外层循环
    x_sol, total_iters, out = utils.solve_with_continuation(
        gl_SGD_inner, x0, A, b, mu_target=mu, opts=opts
    )
    
    return x_sol, total_iters, out


if __name__ == "__main__":
    # 使用 utils 中的数据生成函数
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))
    alpha_0 = 1.0 / np.linalg.norm(A.T @ A, 2)  # 初始步长设置为 1/||A^T A||_2
    # 配置测试参数 (可以根据需要调整)
    opts = {
        'max_iter_out': 30,    # 外层最大迭代
        'mu_0': 100,           # 初始 mu
        'beta': 0.1,           # mu 衰减率
        'max_iter_in': 200,     # 内层最大迭代
        'step_type': 'fixed', # 步长类型,这里指的是先fixed后diminishing
        'alpha0': alpha_0,        # 初始步长
        'verbose': True,
        'max_step': 1.0,
        'min_step': 1e-6,
        'method' : 'gl_SGD_primal'
    
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_SGD_primal(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    
    
    spars_x = utils.sparsity(x_sol) if x_sol is not None else float('nan')
    spars_u = utils.sparsity(u)
    
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')
    img_dir = utils.get_artifact_dir('image')
    log_dir = utils.get_artifact_dir('log', 'gl_SGD_primal')
    results_path = log_dir / 'gl_SGD_primal_results.json'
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
    print('****** Test Results: gl_SGD_primal ******')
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
    
    fvals = out['fvals']
    plt.figure()
    plt.plot(fvals)
    plt.xlabel('Iteration')
    plt.yscale('log')
    plt.ylabel('Objective Value')
    plt.title('Convergence of gl_SGD_primal')
    plt.grid(True)
    plt.savefig(img_dir / 'gl_SGD_primal_convergence.png')
    plt.show()



    with results_path.open('w') as f:
        json.dump(results, f, indent=2)