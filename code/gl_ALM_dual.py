import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt

#GRUOP LASSO的对偶, 引入松弛变量：
#min 0.5 * ||y + b||^2 s.t. A^T y+ s =0, ||s||_{inf, 2} <= mu
#其中 y 是对偶变量, s 是松弛变量, inf,2 范数是逐行计算2范数后取最大值
#由此可构造增广拉格朗日函数:
#L(y, s; x) = 0.5 * ||y + b||^2 - x^T (A^T y+ s) + (rho/2) * ||A^T y+s||^2
# CAVEAT:
#1.ALM不需要再使用连续化策略, 直接使用原始的mu即可.
#2.为简便起见，BCD交替最小化y 和 s, 然后更新乘子 x：x = x - rho * (A^T y + s)
#3.上面的约束函数带负号, c(y, s) = -A^T y - s.
#4. Group Lasso 的对偶问题是强凸的，我们直接使用固定罚因子.


def solve_ALM(x0, A, b, mu, opts):
    max_iter_out = opts.get('max_iter_out', 50)  # 外层(乘子更新)最大次数
    max_iter_in = opts.get('max_iter_in', 100)   # 内层(BCD)最大次数
    rho = opts.get('rho', 10.0)                  # 罚参数 
    verbose = opts.get('verbose', True)
    tol_primal = opts.get('tol_primal', 1e-6)     # 原始残差容忍度 (可行性)
    tol_dual = opts.get('tol_dual', 1e-5)  # 对偶/内层容忍度
    
    m, n = A.shape
    x = x0.copy()
    y = np.zeros((m, 1)) if b.ndim > 1 else np.zeros(m)
    # s: 松弛变量 (n x l 维), 初始化满足约束 s = -A^T y (初始为0)
    s = np.zeros_like(x)
    # rho 固定，系统矩阵 (I + rho A A^T) 永远不变，Cholesky 分解只需要做一次 (O(m^3))，后续全是 O(m^2) 的回代
    AAt = A @ A.T
    eye_m = np.eye(m)
    M_sys = eye_m + rho * AAt
    L_chol = np.linalg.cholesky(M_sys)
    out = {
        'fvals': [],      
        'dual_fvals': [], 
        'prim_res': [],    
        'iters_inner': 0,
        'fval': None
    }
    

    for k in range(max_iter_out):
        for j in range(max_iter_in):
            y_old = y.copy()
            s_old = s.copy()
            
            # --- Update y ---
            # Solve: (I + rho A A^T) y = -b + A(x - rho*s)
            # transform RHS: Ax - b - rho*A*s
            rhs = (A @ x).reshape(b.shape) - b - rho * (A @ s)
            z_solve = np.linalg.solve(L_chol, rhs)
            y = np.linalg.solve(L_chol.T, z_solve)

            # --- Update s ---
            # s = Proj_Ball( -A^T y + x/rho )
            temp = -(A.T @ y) + x / rho
            s = utils.proj_l2_inf_ball(temp, mu)     
            out['iters_inner'] += 1

            dy = np.linalg.norm(y - y_old)
            ds = np.linalg.norm(s - s_old)
            if max(dy, ds) < tol_dual:
                break
        
        # Update: x = x - rho * (A^T y + s)
        constraint_res = A.T @ y + s
        norm_res = np.linalg.norm(constraint_res, 'fro')
        
        x = x - rho * constraint_res
        f_curr = utils.calc_objective(x, A, b, mu)
        f_dual = -0.5 * np.sum(y**2) - np.sum(y * b)
        
        out['fvals'].append(f_curr)
        out['dual_fvals'].append(f_dual)
        out['prim_res'].append(norm_res)
        
        fit_err = np.linalg.norm(A @ x - b, 'fro')

        if norm_res < tol_primal:
            break

    out['fval'] = out['fvals'][-1] if out['fvals'] else f_curr
    # Return outer iteration count (number of recorded fvals) as the canonical "iters" value
    outer_iters = len(out['fvals'])
    return x, outer_iters, out



def gl_ALM_dual(x0, A, b, mu, opts=None):
    if opts is None: opts = {}
    opts["method"] = "gl_ALM_dual"
    if 'rho' not in opts: opts['rho'] = 200.0
    if 'max_iter_out' not in opts: opts['max_iter_out'] = 100
    if 'verbose' not in opts: opts['verbose'] = False
    x_sol, total_iters, out = solve_ALM(x0, A, b, mu, opts)
    
    return x_sol, total_iters, out


if __name__ == "__main__":
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))

    opts = {
        'max_iter_out': 100,    # ALM 外层迭代
        'max_iter_in': 50,      # BCD 内层迭代
        
        'rho': 20.0,             # 固定罚参数
        'verbose': True,
        'method' : 'gl_ALM_dual',
        'tol_primal': 1e-6,           
        'tol_dual': 1e-5         
    }

    start_time = time.time()
    x_sol, outer_iters, out = gl_ALM_dual(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time

    # out contains inner iteration counter in 'iters_inner'
    inner_iters = out.get('iters_inner')

    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real

    x_final_sparse = x_sol.copy()

    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    spars_x = utils.sparsity(x_final_sparse) if x_sol is not None else float('nan')
    spars_u = utils.sparsity(u)

    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')

    log_dir = utils.get_artifact_dir('log', 'gl_ALM_dual')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_ALM_dual_results.json'

    results = {
        'CPU Time (s)': cpu_time,
        'Iterations (Inner)': inner_iters,
        'Outer Iters': outer_iters,
        'f(u)': f_real,
        'f(x)': fval,
        'f(x)-f(u)': err_f,
        '||x-u||_F': err_x,
        '||u||_F': norm_u,
        '||x||_F': norm_x,
        'Sparsity(u)': spars_u,
        'Sparsity(x)': spars_x,
    }

    print('-' * 85)
    print('****** Test Results: gl_ALM_dual ******')
    print('-' * 85)
    print(f"{'Metric':<25} | Value")
    print('-' * 85)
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
    print('-' * 85 + '\n')
    
    # 绘图
    if out.get('fvals'):
        plt.figure(figsize=(10, 5))
        
        # 子图1: 原问题目标函数收敛
        plt.subplot(1, 2, 1)
        plt.plot(out['fvals'], label='Primal Obj')
        plt.axhline(y=f_real, color='r', linestyle=':', label='Optimal f*')
        plt.xlabel('Outer Iteration')
        plt.yscale('log')
        plt.ylabel('Objective Value')
        plt.title('Convergence of gl_ALM_dual (Obj)')
        plt.legend()
        plt.grid(True)
        
        # 子图2: 约束违反量收敛
        plt.subplot(1, 2, 2)
        plt.plot(out['prim_res'], color='orange')
        plt.xlabel('Outer Iteration')
        plt.yscale('log')
        plt.ylabel('Constraint Violation ||A\'y + s||')
        plt.title('Primal Feasibility')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(img_dir / 'gl_ALM_dual_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)