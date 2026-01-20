"""
Group LASSO Quick Start Example

This example demonstrates how to use different solvers to solve a Group LASSO problem.
"""

import sys
from pathlib import Path

# Add the code directory to Python path
code_dir = Path(__file__).parent.parent / "code"
sys.path.insert(0, str(code_dir))

import numpy as np
from utils import generate_data, calc_objective, sparsity
from gl_ProxGD_primal import gl_ProxGD_primal
from gl_FProxGD_primal import gl_FProxGD_primal

def main():
    print("=" * 60)
    print("Group LASSO Quick Start Example")
    print("=" * 60)
    
    # Generate test data
    print("\n1. Generating test data...")
    x0, A, b, mu, u_true = generate_data(seed=42)
    print(f"   Problem size: A is {A.shape[0]} x {A.shape[1]}, x is {x0.shape[0]} x {x0.shape[1]}")
    print(f"   Regularization parameter: mu = {mu}")
    print(f"   True solution sparsity: {sparsity(u_true):.2%}")
    
    # Configure solver options
    opts_prox = {
        'max_iter_out': 10,
        'mu_0': 10,
        'beta': 0.05,
        'max_iter_in': 50,
        'step_type': 'bb',
        'linesearch': True,
        'verbose': False,
        'tol': 1e-6,
        'tol_in': 1e-6
    }
    
    opts_fprox = {
        'max_iter_out': 10,
        'mu_0': 10,
        'beta': 0.05,
        'max_iter_in': 50,
        'verbose': False,
        'tol': 1e-6,
        'tol_in': 1e-6
    }
    
    # Solve with Proximal Gradient Descent
    print("\n2. Solving with Proximal Gradient Descent (ProxGD)...")
    x_prox, iters_prox, info_prox = gl_ProxGD_primal(x0.copy(), A, b, mu, opts_prox)
    obj_prox = calc_objective(x_prox, A, b, mu)
    sparse_prox = sparsity(x_prox)
    
    print(f"   Iterations: {iters_prox}")
    print(f"   Objective value: {obj_prox:.6f}")
    print(f"   Solution sparsity: {sparse_prox:.2%}")
    print(f"   Relative error to ground truth: {np.linalg.norm(x_prox - u_true) / np.linalg.norm(u_true):.3e}")
    
    # Solve with Fast Proximal Gradient Descent
    print("\n3. Solving with Fast Proximal Gradient Descent (FProxGD)...")
    x_fprox, iters_fprox, info_fprox = gl_FProxGD_primal(x0.copy(), A, b, mu, opts_fprox)
    obj_fprox = calc_objective(x_fprox, A, b, mu)
    sparse_fprox = sparsity(x_fprox)
    
    print(f"   Iterations: {iters_fprox}")
    print(f"   Objective value: {obj_fprox:.6f}")
    print(f"   Solution sparsity: {sparse_fprox:.2%}")
    print(f"   Relative error to ground truth: {np.linalg.norm(x_fprox - u_true) / np.linalg.norm(u_true):.3e}")
    
    # Compare results
    print("\n4. Comparison:")
    print(f"   {'Method':<15} {'Iterations':<12} {'Obj Value':<15} {'Sparsity':<10}")
    print(f"   {'-'*52}")
    print(f"   {'ProxGD':<15} {iters_prox:<12} {obj_prox:<15.6f} {sparse_prox:<10.2%}")
    print(f"   {'FProxGD':<15} {iters_fprox:<12} {obj_fprox:<15.6f} {sparse_fprox:<10.2%}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  - Try modifying the solver options")
    print("  - Test other solvers (see code/Test_group_lasso.py)")
    print("  - Experiment with different problem sizes")
    print("=" * 60)

if __name__ == "__main__":
    main()
