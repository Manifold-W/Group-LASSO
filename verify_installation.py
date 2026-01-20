"""
验证 Group LASSO 项目安装
Verify Group LASSO Project Installation

运行此脚本检查所有依赖是否正确安装
Run this script to check if all dependencies are correctly installed
"""

import sys
from pathlib import Path

print("=" * 60)
print("Group LASSO Installation Verification")
print("=" * 60)

# Check Python version
print(f"\n1. Python Version: {sys.version}")
if sys.version_info < (3, 8):
    print("   ❌ ERROR: Python 3.8 or higher is required")
    sys.exit(1)
else:
    print("   ✅ Python version OK")

# Check core dependencies
print("\n2. Checking Core Dependencies...")

required_packages = {
    'numpy': 'NumPy',
    'matplotlib': 'Matplotlib',
}

optional_packages = {
    'cvxpy': 'CVXPy',
    'mosek': 'MOSEK',
    'gurobipy': 'Gurobi',
}

missing_required = []
for module, name in required_packages.items():
    try:
        __import__(module)
        print(f"   ✅ {name} installed")
    except ImportError:
        print(f"   ❌ {name} NOT installed")
        missing_required.append(name)

if missing_required:
    print(f"\n   ERROR: Missing required packages: {', '.join(missing_required)}")
    print("   Install with: pip install -r requirements.txt")
    sys.exit(1)

print("\n3. Checking Optional Dependencies...")
for module, name in optional_packages.items():
    try:
        __import__(module)
        print(f"   ✅ {name} installed")
    except ImportError:
        print(f"   ⚠️  {name} NOT installed (optional)")

# Check project structure
print("\n4. Checking Project Structure...")

code_dir = Path(__file__).parent / "code"
if not code_dir.exists():
    print("   ❌ ERROR: 'code' directory not found")
    sys.exit(1)

required_files = [
    "code/utils.py",
    "code/Test_group_lasso.py",
    "code/gl_ProxGD_primal.py",
    "code/config/solvers.json",
]

missing_files = []
for file_path in required_files:
    full_path = Path(__file__).parent / file_path
    if full_path.exists():
        print(f"   ✅ {file_path}")
    else:
        print(f"   ❌ {file_path} NOT found")
        missing_files.append(file_path)

if missing_files:
    print(f"\n   ERROR: Missing files: {', '.join(missing_files)}")
    sys.exit(1)

# Try to import project modules
print("\n5. Testing Project Imports...")

sys.path.insert(0, str(code_dir))

try:
    import utils
    print("   ✅ utils module OK")
except Exception as e:
    print(f"   ❌ Failed to import utils: {e}")
    sys.exit(1)

try:
    from gl_ProxGD_primal import gl_ProxGD_primal
    print("   ✅ gl_ProxGD_primal module OK")
except Exception as e:
    print(f"   ❌ Failed to import gl_ProxGD_primal: {e}")
    sys.exit(1)

# Quick functionality test
print("\n6. Running Quick Functionality Test...")

try:
    import numpy as np
    
    # Generate small test data
    x0, A, b, mu, u = utils.generate_data(seed=42)
    print(f"   ✅ Data generation OK (size: {A.shape})")
    
    # Test a simple solver
    opts = {
        'max_iter_out': 2,
        'mu_0': 10,
        'beta': 0.1,
        'max_iter_in': 10,
        'verbose': False,
        'tol': 1e-3,
        'tol_in': 1e-3
    }
    
    x, iters, info = gl_ProxGD_primal(x0.copy(), A, b, mu, opts)
    print(f"   ✅ Solver execution OK (iterations: {iters})")
    
    # Test objective calculation
    obj = utils.calc_objective(x, A, b, mu)
    print(f"   ✅ Objective calculation OK (value: {obj:.6f})")
    
except Exception as e:
    print(f"   ❌ Functionality test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Success
print("\n" + "=" * 60)
print("✅ All checks passed! Installation verified successfully.")
print("=" * 60)
print("\nNext steps:")
print("  - Run examples: python examples/quick_start.py")
print("  - Run full benchmark: python code/Test_group_lasso.py")
print("  - Read documentation: docs/README.md")
print("=" * 60)
