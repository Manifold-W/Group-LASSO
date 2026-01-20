# Examples

This directory contains example scripts demonstrating how to use the Group LASSO solvers.

## Available Examples

### 1. Quick Start (`quick_start.py`)

A simple example demonstrating basic usage of two solvers (ProxGD and FProxGD) on generated test data.

```bash
python quick_start.py
```

**What it does:**
- Generates synthetic Group LASSO problem
- Solves with Proximal Gradient Descent
- Solves with Fast Proximal Gradient Descent
- Compares the results

### 2. Custom Data (`custom_data.py`)

Shows how to solve Group LASSO on your own custom data.

```bash
python custom_data.py
```

**What it does:**
- Creates custom observation matrix and ground truth
- Solves the problem with configurable parameters
- Analyzes sparsity pattern recovery
- Computes precision and recall metrics

## Running All Examples

To run all examples:

```bash
# On Unix/Linux/Mac
for file in *.py; do python "$file"; done

# On Windows
for %f in (*.py) do python %f
```

## Creating Your Own Examples

To create your own example:

1. Import the necessary modules from the `code` directory
2. Generate or load your data
3. Configure solver options
4. Run the solver
5. Analyze results

Example template:

```python
import sys
from pathlib import Path

# Add code directory to path
code_dir = Path(__file__).parent.parent / "code"
sys.path.insert(0, str(code_dir))

import numpy as np
from utils import generate_data, calc_objective
from gl_ProxGD_primal import gl_ProxGD_primal

# Your code here
x0, A, b, mu, u_true = generate_data()

opts = {
    'max_iter_out': 10,
    'mu_0': 10,
    'beta': 0.05,
    'max_iter_in': 50,
    'verbose': False
}

x_sol, iters, info = gl_ProxGD_primal(x0, A, b, mu, opts)
print(f"Solution found in {iters} iterations")
```

## Tips

- Start with `quick_start.py` to understand the basic workflow
- Use `custom_data.py` as a template for your own problems
- Adjust solver parameters based on your problem characteristics
- For larger problems, consider using commercial solvers (MOSEK/Gurobi)
- Monitor convergence by setting `verbose=True` in options
