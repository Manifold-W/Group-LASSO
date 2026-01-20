import numpy as np
import cvxpy as cp
import time
import json
import contextlib
from utils import generate_data, sparsity, get_artifact_dir, get_artifact_file


def gl_cvx_mosek(x0, A, b, mu, opts=None):
	"""Group Lasso solved via CVXPY calling MOSEK."""
	if opts is None:
		opts = {}

	m, n = A.shape
	l = b.shape[1]
	X = cp.Variable((n, l))
	objective = 0.5 * cp.sum_squares(A @ X - b) + mu * cp.sum(cp.norm(X, 2, axis=1))
	prob = cp.Problem(cp.Minimize(objective))

	log_dir = get_artifact_dir('log', 'gl_cvx_mosek')
	log_file = log_dir / 'gl_cvx_mosek.log'
	result_file = log_dir / 'gl_cvx_mosek_result.json'

	mosek_params = dict(opts.get('mosek_params', {}) or {})
	mosek_params.setdefault('MSK_IPAR_LOG', 0)
	mosek_params.setdefault('MSK_IPAR_LOG_INTPNT', 0)

	start = time.time()
	with open(log_file, 'w') as lf, contextlib.redirect_stdout(lf):
		prob.solve(solver=cp.MOSEK, verbose=False, mosek_params=mosek_params)
	elapsed = time.time() - start

	out = {
		'fval': prob.value,
		'time': elapsed,
		'log_path': str(log_file),
		'result_path': str(result_file)
	}


	return X.value, -1, out


if __name__ == "__main__":
	x0, A, b, mu, u = generate_data(97006855)
	f_real = 0.5 * np.linalg.norm(A @ u - b, 'fro')**2 + mu * np.sum(np.linalg.norm(u, axis=1))

	start_time = time.time()
	x_sol, iter_num, out = gl_cvx_mosek(x0, A, b, mu, {})
	end_time = time.time()

	cpu_time = end_time - start_time
	fval = out['fval']
	norm_x = np.linalg.norm(x_sol, 'fro') 
	norm_u = np.linalg.norm(u, 'fro')
	err_f = fval - f_real
	err_x = np.linalg.norm(x_sol - u, 'fro')
 

	spars_x = sparsity(x_sol)
	spars_u = sparsity(u)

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

	print('-' * 60)
	print('****** Test Results: gl_cvx_mosek ******')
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

	results_path = get_artifact_file('log', 'gl_cvx_mosek', 'gl_cvx_mosek_results.json')
	with results_path.open('w') as f:
		json.dump(results, f, indent=2)
