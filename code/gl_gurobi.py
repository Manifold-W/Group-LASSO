import numpy as np
import time
import json
import gurobipy as gp

from utils import generate_data, sparsity, get_artifact_dir


def gl_gurobi(x0, A, b, mu, opts=None):
    """Group Lasso via Gurobi solved as an SOCP."""

    if opts is None:
        opts = {}

    m, n = A.shape
    l = b.shape[1]

    solver_dir = get_artifact_dir('log', 'gl_gurobi')
    log_file = solver_dir / 'solver.log'

    start = time.time()

    with gp.Model('GroupLasso') as model:
        model.Params.OutputFlag = 0
        model.Params.QCPDual = 0
        model.Params.Threads = opts.get('threads', 0)
        model.Params.LogFile = str(log_file)

        X = model.addMVar((n, l), lb=-gp.GRB.INFINITY, name='X')
        R = model.addMVar((m, l), lb=-gp.GRB.INFINITY, name='R')
        s = model.addMVar(n, lb=0.0, name='s')

        X.Start = x0
        model.addConstr(R == A @ X - b)

        for i in range(n):
            model.addGenConstrNorm(s[i], X[i, :], 2.0)

        quad_obj = 0.5 * sum(R[:, j] @ R[:, j] for j in range(l))
        lin_obj = mu * s.sum()
        model.setObjective(quad_obj + lin_obj, gp.GRB.MINIMIZE)

        model.optimize()

        status = model.Status
        #iter_num = int(getattr(model, 'IterCount', -1))
        iter_num=-1# Gurobi不提供迭代次数，只能从日志中解析，暂时不处理
        fval = getattr(model, 'ObjVal', None)
        x_sol = X.X.copy()

    elapsed = time.time() - start

    status_lookup = {2: 'OPTIMAL', 3: 'INFEASIBLE', 4: 'INF_OR_UNBD', 9: 'TIME_LIMIT'}
    status_str = status_lookup.get(status, str(status))

    out = {
        'fval': fval,
        'status': status_str,
        'iter': iter_num,
        'time': elapsed,
        'log_path': str(log_file),
        'solution_path': None,
    }

    return x_sol, iter_num, out


if __name__ == '__main__':
    gp.Model().dispose()
    x0, A, b, mu, u = generate_data(97006855)
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))

    start_time = time.time()
    x_sol, iter_num, out = gl_gurobi(x0, A, b, mu, {})
    end_time = time.time()

    cpu_time = end_time - start_time
    fval = out.get('fval')
    err_f = None if fval is None else fval - f_real
    err_x = np.linalg.norm(x_sol - u, 'fro') if x_sol is not None else float('nan')
    spars_x = sparsity(x_sol) if x_sol is not None else float('nan')
    spars_u = sparsity(u)
    norm_u = np.linalg.norm(u, 'fro')
    norm_x = np.linalg.norm(x_sol, 'fro') if x_sol is not None else float('nan')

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
        'Status': out.get('status', 'UNKNOWN'),
    }

    print('-' * 60)
    print('****** Test Results: gl_gurobi ******')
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

    solver_dir = get_artifact_dir('log', 'gl_gurobi')
    results_path = solver_dir / 'gl_gurobi_results.json'
    with results_path.open('w') as f:
        json.dump(results, f, indent=2)


