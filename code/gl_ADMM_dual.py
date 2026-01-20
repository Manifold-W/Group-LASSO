import numpy as np
import time
import utils
import os
import json
import matplotlib.pyplot as plt

def solve_ADMM_dual(x0, A, b, mu, opts):

    max_iter = opts.get('max_iter_out', 100)
    rho = opts.get('rho', 10.0)             
    verbose = opts.get('verbose', True)
    tol_primal = opts.get('tol_primal', 1e-7)        
    tol_dual = opts.get('tol_dual', 1e-6)     
    
    mu_factor = opts.get('mu_factor', 10.0)
    tau_inc = opts.get('tau_inc', 2.0)
    tau_dec = opts.get('tau_dec', 2.0)
    check_period = opts.get('check_period', 10)    
    m, n = A.shape
    l = b.shape[1]
    x = x0.copy()
    y = np.zeros((m, l))
    z = np.zeros_like(x)
    AAt = A @ A.T
    eye_m = np.eye(m)
    M_sys = eye_m + rho * AAt
    L_chol = np.linalg.cholesky(M_sys)
    out = {
        'fvals': [],       
        'dual_fvals': [],  
        'prim_res': [],    
        'dual_res': [],    
        'iter': 0,
        'fval': None
    }
    


    for k in range(max_iter):
        z_old = z.copy()

        # Equation: (I + rho A A^T) y = -b + A x - rho A z
        rhs = -b + (A @ x) - rho * (A @ z)
        temp = np.linalg.solve(L_chol, rhs)
        y = np.linalg.solve(L_chol.T, temp)

        v = x / rho - (A.T @ y) 
        z = utils.proj_l2_inf_ball(v, mu)

        resid = A.T @ y + z
        x = x - rho * resid
        
        # 计算残差
        norm_prim = np.linalg.norm(resid, 'fro') # primal residual
        dual_resid_matrix = rho * (A @ (z - z_old)) # dual residual
        norm_dual = np.linalg.norm(dual_resid_matrix, 'fro')

        f_curr = utils.calc_objective(x, A, b, mu)
        f_dual_val = 0.5 * np.sum(y**2) + np.sum(y * b)
        
        out['fvals'].append(f_curr)
        out['dual_fvals'].append(f_dual_val)
        out['prim_res'].append(norm_prim)
        out['dual_res'].append(norm_dual)
        if k % check_period == 0 and k > 0:
            rho_changed = False
            # 情况 1: 原始残差过大，增大 rho 以加强约束
            if norm_prim > mu_factor * norm_dual:
                rho = rho * tau_inc
                rho_changed = True

            # 情况 2: 对偶残差过大，减小 rho 以允许变量变动
            elif norm_dual > mu_factor * norm_prim:
                rho = rho / tau_dec
                rho_changed = True

            if rho_changed:
                M_sys = np.eye(m) + rho * AAt
                L_chol = np.linalg.cholesky(M_sys)
        if norm_dual < tol_dual and norm_prim < tol_primal:
            break

    out['iter'] = k + 1
    out['fval'] = out['fvals'][-1] if out['fvals'] else f_curr
    return x, out['iter'], out

def gl_ADMM_dual(x0, A, b, mu, opts=None):
    if opts is None: opts = {}
    opts["method"] = "gl_ADMM_dual"
    if 'rho' not in opts: opts['rho'] = 20.0
    if 'max_iter_out' not in opts: opts['max_iter_out'] = 100
    if 'verbose' not in opts: opts['verbose'] = False
    
    x_sol, total_iters, out = solve_ADMM_dual(x0, A, b, mu, opts)
    return x_sol, total_iters, out


if __name__ == "__main__":
    x0, A, b, mu, u = utils.generate_data()
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))

    opts = {
        'max_iter_out': 200,    
        'rho': 20,            
        'verbose': True,        
        'method' : 'gl_ADMM_dual',
        'tol_primal': 1e-6,          
        "tol_dual": 1e-5,
        "mu_factor": 10.0,
        "tau_inc": 4.0,
        "tau_dec": 4.0,
        "check_period": 10
      
    }

    start_time = time.time()
    x_sol, iter_num, out = gl_ADMM_dual(x0, A, b, mu, opts)
    end_time = time.time()

    cpu_time = end_time - start_time
    
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real

    # 结果统计
    x_final_sparse = x_sol.copy().reshape(u.shape)
    
    err_x = np.linalg.norm(x_final_sparse - u, 'fro')
    spars_x = utils.sparsity(x_final_sparse)
    spars_u = utils.sparsity(u)
    
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_final_sparse, 'fro')

    log_dir = utils.get_artifact_dir('log', 'gl_ADMM_dual')
    img_dir = utils.get_artifact_dir('image')
    results_path = log_dir / 'gl_ADMM_dual_results.json'
    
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
    }

    print('-' * 85)
    print('****** Test Results: gl_ADMM_dual ******')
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
    
    if out.get('fvals'):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(out['fvals'], label='Primal Obj')
        plt.axhline(y=f_real, color='r', linestyle=':', label='Optimal f*')
        plt.xlabel('Iteration')
        plt.yscale('log')
        plt.ylabel('Objective Value')
        plt.title('Convergence of gl_ADMM_dual')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(out['prim_res'], label='Primal Res ||A\'y+z||')
        plt.plot(out['dual_res'], label='Dual Res')
        plt.xlabel('Iteration')
        plt.yscale('log')
        plt.ylabel('Residuals')
        plt.title('ADMM Residuals')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(img_dir / 'gl_ADMM_dual_convergence.png')
        plt.show()

    with results_path.open('w') as f:
        json.dump(results, f, indent=2)