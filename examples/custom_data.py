"""
Custom Data Example

This example shows how to solve Group LASSO on your own data.
"""

import sys
from pathlib import Path

# Add the code directory to Python path
code_dir = Path(__file__).parent.parent / "code"
sys.path.insert(0, str(code_dir))

import numpy as np
from utils import calc_objective, sparsity
from gl_ProxGD_primal import gl_ProxGD_primal

def main():
    print("=" * 60)
    print("Group LASSO with Custom Data")
    print("=" * 60)
    
    # Create custom data
    print("\n1. Creating custom data...")
    
    # Problem dimensions
    m = 100  # number of observations
    n = 200  # number of features
    l = 2    # dimension of each group
    
    # Generate random observation matrix
    np.random.seed(123)
    A = np.random.randn(m, n) / np.sqrt(m)
    
    # Generate sparse ground truth
    k = 20  # number of non-zero groups
    u_true = np.zeros((n, l))
    active_groups = np.random.choice(n, k, replace=False)
    u_true[active_groups, :] = np.random.randn(k, l)
    
    # Generate observations with noise
    noise_level = 0.01
    b = A @ u_true + noise_level * np.random.randn(m, l)
    
    # Set regularization parameter
    mu = 0.01
    
    print(f"   Observation matrix A: {A.shape}")
    print(f"   Observation vector b: {b.shape}")
    print(f"   Number of groups: {n}")
    print(f"   Group dimension: {l}")
    print(f"   True number of active groups: {k} ({k/n:.1%})")
    print(f"   Regularization parameter: {mu}")
    
    # Initial point
    x0 = np.zeros((n, l))
    
    # Configure solver
    opts = {
        'max_iter_out': 15,
        'mu_0': 1.0,
        'beta': 0.1,
        'max_iter_in': 100,
        'step_type': 'bb',
        'linesearch': True,
        'verbose': False,
        'tol': 1e-6,
        'tol_in': 1e-6
    }
    
    # Solve
    print("\n2. Solving with Proximal Gradient Descent...")
    x_sol, iters, info = gl_ProxGD_primal(x0, A, b, mu, opts)
    
    # Analyze solution
    obj_val = calc_objective(x_sol, A, b, mu)
    sol_sparsity = sparsity(x_sol)
    reconstruction_error = np.linalg.norm(A @ x_sol - b) / np.linalg.norm(b)
    relative_error = np.linalg.norm(x_sol - u_true) / np.linalg.norm(u_true)
    
    print(f"\n3. Results:")
    print(f"   Iterations: {iters}")
    print(f"   Objective value: {obj_val:.6f}")
    print(f"   Solution sparsity: {sol_sparsity:.2%}")
    print(f"   Reconstruction error: {reconstruction_error:.3e}")
    print(f"   Relative error to ground truth: {relative_error:.3e}")
    
    # Find active groups
    group_norms = np.linalg.norm(x_sol, axis=1)
    threshold = 1e-4
    active_groups_found = np.where(group_norms > threshold)[0]
    
    print(f"\n4. Sparsity pattern:")
    print(f"   True active groups: {len(active_groups)}")
    print(f"   Found active groups: {len(active_groups_found)}")
    
    # Calculate true positives, false positives, false negatives
    true_active_set = set(active_groups)
    found_active_set = set(active_groups_found)
    
    true_positives = len(true_active_set & found_active_set)
    false_positives = len(found_active_set - true_active_set)
    false_negatives = len(true_active_set - found_active_set)
    
    print(f"   True positives: {true_positives}")
    print(f"   False positives: {false_positives}")
    print(f"   False negatives: {false_negatives}")
    
    if len(found_active_set) > 0:
        precision = true_positives / len(found_active_set)
        recall = true_positives / len(true_active_set)
        print(f"   Precision: {precision:.2%}")
        print(f"   Recall: {recall:.2%}")
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
