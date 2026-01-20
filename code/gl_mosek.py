import numpy as np
import time
import json
from mosek.fusion import Model, Domain, ObjectiveSense, Expr
from utils import generate_data, sparsity, get_artifact_dir, get_artifact_file


def gl_mosek(x0, A, b, mu, opts=None):
    """Group Lasso via native MOSEK Fusion API."""
    if opts is None:
        opts = {}

    m, n = A.shape
    l = b.shape[1]

    log_dir = get_artifact_dir('log', 'gl_mosek')
    log_file = log_dir / "gl_mosek.log"
    log_file.write_text("")

    start = time.time()
    with Model("Group Lasso via MOSEK") as M, log_file.open("w") as log_stream:
        M.setLogHandler(log_stream)

        X = M.variable("X", [n, l], Domain.unbounded())
        Y = M.variable("Y", [m, l], Domain.unbounded())
        t = M.variable("t", 1, Domain.unbounded())
        s = M.variable("s", n, Domain.unbounded())

        objective = Expr.add(Expr.mul(0.5, t), Expr.mul(mu, Expr.sum(s)))
        M.objective("obj", ObjectiveSense.Minimize, objective)

        Eq = Expr.sub(Expr.add(Expr.mul(A, X), Y), b)
        Ineq_1 = Expr.vstack(
            Expr.add(1.0, t),
            Expr.flatten(Expr.mul(2.0, Y)),
            Expr.add(1.0, Expr.mul(-1.0, t))
        )
        M.constraint("Eq", Eq, Domain.equalsTo(0.0))
        M.constraint("Ineq_1", Ineq_1, Domain.inQCone())

        for i in range(n):
            row_i = Expr.flatten(X.slice([i, 0], [i + 1, l]))
            Ineq_tmp = Expr.vstack(s.index(i), row_i)
            M.constraint(f"Ineq_2_{i}", Ineq_tmp, Domain.inQCone())

        M.solve()
        elapsed = time.time() - start
        fval = M.primalObjValue()
        try:
            iter_num = M.getSolverIntInfo("MSK_IINF_OPTIMIZER_ITERATIONS")
        except NameError:
            iter_num = -1
        status = str(M.getPrimalSolutionStatus())

        x_sol = np.array(X.level()).reshape(n, l)

    out = {
        "fval": fval,
        "status": status,
        "iter": iter_num,
        "time": elapsed,
        "log_path": str(log_file)
    }
    return x_sol, iter_num, out


if __name__ == "__main__":
    x0, A, b, mu, u = generate_data(97006855)
    f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))

    start_time = time.time()
    x_sol, iter_num, out = gl_mosek(x0, A, b, mu, {})
    end_time = time.time()

    cpu_time = end_time - start_time
    #注意区分cpu_time和out['time'], 前者是总时间，后者是求解器时间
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
        'log_path': out.get('log_path')
    }

    print('-' * 60)
    print('****** Test Results: gl_mosek ******')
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
    print('-' * 60 + '\n')

    results_path = get_artifact_file('log', 'gl_mosek', 'gl_mosek_results.json')
    with results_path.open('w') as f:
        json.dump(results, f, indent=2)
        

        