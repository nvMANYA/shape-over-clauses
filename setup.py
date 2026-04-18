from setuptools import setup, find_packages

setup(
    name="shape-over-clauses",
    version="1.0.0",
    description="EBM vs Tsetlin Machine for Financial Risk Classification",
    author="[Your Name]",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23.0",
        "pandas>=1.5.0",
        "scikit-learn>=1.2.0",
        "interpret>=0.4.0",
        "imbalanced-learn>=0.10.0",
        "xgboost>=1.7.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "ucimlrepo>=0.0.3",
    ],
)
