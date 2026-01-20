from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="group-lasso-solvers",
    version="1.0.0",
    author="Wu Zekun",
    author_email="wuzekun@stu.pku.edu.cn",
    description="A comprehensive benchmark of optimization algorithms for Group LASSO problems",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Manifold-W/Group-LASSO",
    packages=find_packages(where="code"),
    package_dir={"": "code"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "gurobi": ["gurobipy>=11.0.0"],
        "mosek": ["Mosek>=10.0.0"],
        "all": ["gurobipy>=11.0.0", "Mosek>=10.0.0"],
    },
)
