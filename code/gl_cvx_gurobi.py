import numpy as np
import cvxpy as cp
import time
from utils import generate_data, sparsity, get_artifact_dir, get_artifact_file
import json
#运行时间在main.py中评估, 这里不做时间记录
def gl_cvx_gurobi(x0, A, b, mu, opts={}):
    """Group Lasso via CVXPY with Gurobi solver."""
    m, n = A.shape
    l = b.shape[1]
    X = cp.Variable((n, l))
    objective = 0.5 * cp.sum_squares(A @ X - b) + mu * cp.sum(cp.norm(X, 2, axis=1))
    prob = cp.Problem(cp.Minimize(objective))

    log_dir = get_artifact_dir('log', 'gl_cvx_gurobi')
    log_file = log_dir / "gl_cvx_gurobi.log"
    result_file = log_dir / "gl_cvx_gurobi_result.sol"
    log_file.write_text('')
    result_file.write_text('')
    gurobi_params = {
        "LogFile": str(log_file),
        "ResultFile": str(result_file),
        "QCPDual": 0,
        "OutputFlag": 0
    }
    start = time.time()
    prob.solve(solver=cp.GUROBI, verbose=False, **gurobi_params)
    elapsed = time.time() - start
    iter_num = -1
    # CVX不能直接提供迭代次数，需要从日志文件中解析，这里先不处理
    out = {
        "fval": prob.value,
        "time": elapsed,
        "log_path": str(log_file),
        "sol_path": str(gurobi_params["ResultFile"]),
    }
    
    return X.value, iter_num, out


if __name__ == "__main__":
    x0, A, b, mu, u = generate_data(97006855)
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + \
             mu * np.sum(np.linalg.norm(u, axis=1))
    norm_x = np.linalg.norm(u, 'fro')

    
    start_time = time.time()
    x, iter, out = gl_cvx_gurobi(x0, A, b, mu, {})
    end_time = time.time()
    
    ######### Evaluate results #########
    time = end_time - start_time   
    iter = iter
    fval = out['fval']
    err_f = fval - f_real
    err_x = np.linalg.norm(x - u, 'fro')
    norm_x = np.linalg.norm(x, 'fro') 
    norm_u = np.linalg.norm(u, 'fro')
    spars = sparsity(x)  
    spars_real = sparsity(u)
    
    ####################################
    results = {
        
        "CPU Time (s)": time,
        "Iterations": iter,
        "f(u)": f_real,
        "f(x)": fval,
        "f(x)-f(u)": err_f,
        "||x-u||_F": err_x,
        "||u||_F": norm_u,
        "||x||_F": norm_x,
        "Sparsity(u)": spars_real,
        "Sparsity(x)": spars
    }
    
    print("-" * 60)
    print("****** Test Results: gl_cvx_gurobi ******")
    print("-" * 60)
    print(f"{'Metric':<25} | {'Value'}")
    print("-" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key:<25} | {value:.4e}" if value < 1e-2 or value > 1e4 else f"{key:<25} | {value:.4f}")
        else:
            print(f"{key:<25} | {value}")
    print("-" * 60 + "\n")
    
    # Save results to file
    results_path = get_artifact_file('log', 'gl_cvx_gurobi', 'gl_cvx_gurobi_results.json')
    with results_path.open("w") as f:
        json.dump(results, f, indent=2)