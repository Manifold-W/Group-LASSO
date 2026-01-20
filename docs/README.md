# Documentation

This directory contains comprehensive documentation for the Group LASSO Solvers project.

## Table of Contents

1. [Algorithms](algorithms.md) - 详细的算法说明和理论分析
2. [API Reference](api_reference.md) - 完整的 API 文档

## Quick Links

### For Users

- **Getting Started**: See main [README.md](../README.md)
- **Examples**: Check [examples/](../examples/) directory
- **Algorithm Selection**: See [algorithms.md](algorithms.md#choosing-the-right-solver)

### For Developers

- **Contributing**: See [CONTRIBUTING.md](../CONTRIBUTING.md)
- **API Reference**: See [api_reference.md](api_reference.md)
- **Code Structure**: All solver implementations are in `code/` directory

## Documentation Overview

### algorithms.md

包含以下内容：
- 问题定义和数学表述
- 各种算法的详细描述
- 收敛性分析
- 参数调优指南
- 算法选择建议

Contains:
- Problem definition and mathematical formulation
- Detailed algorithm descriptions
- Convergence analysis
- Parameter tuning guide
- Algorithm selection recommendations

### api_reference.md

包含以下内容：
- 完整的函数接口文档
- 参数说明
- 返回值格式
- 使用示例
- 配置文件格式

Contains:
- Complete function interface documentation
- Parameter descriptions
- Return value formats
- Usage examples
- Configuration file format

## Additional Resources

### Mathematical Background

Group LASSO 是标准 LASSO 的扩展，用于处理具有组结构的特征选择问题。

Group LASSO extends standard LASSO for feature selection with grouped variables.

**Key Properties:**
- Induces group sparsity
- Selects entire groups of variables together
- Reduces to standard LASSO when each group has one variable

### Related Papers

1. **Original Group LASSO Paper**:
   - Yuan, M., & Lin, Y. (2006). Model selection and estimation in regression with grouped variables.

2. **Proximal Gradient Methods**:
   - Beck, A., & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm.

3. **ADMM**:
   - Boyd, S., et al. (2011). Distributed optimization and statistical learning via ADMM.

### Online Resources

- [CVXPy Documentation](https://www.cvxpy.org/)
- [MOSEK Documentation](https://docs.mosek.com/)
- [Gurobi Documentation](https://www.gurobi.com/documentation/)
- [Proximal Operators Repository](http://proximity-operator.net/)

## Building Documentation

If you want to generate HTML documentation from these markdown files, you can use tools like:

```bash
# Using pandoc
pandoc algorithms.md -o algorithms.html

# Using mkdocs (if you set it up)
mkdocs build
```

## Contributing to Documentation

When contributing documentation:

1. Use clear, concise language
2. Provide code examples
3. Include mathematical formulations when relevant
4. Support both English and Chinese (if possible)
5. Keep formatting consistent

## Questions?

If you have questions about the documentation:

1. Check the [Issues](https://github.com/Manifold-W/Group-LASSO/issues) page
2. Create a new issue with the "documentation" label
3. Refer to [CONTRIBUTING.md](../CONTRIBUTING.md) for more details
