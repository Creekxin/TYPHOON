"""Setup script for Typhoon Sim — intelligent maritime typhoon evasion system."""

from setuptools import setup, find_packages

setup(
    name="typhoon-sim",
    version="1.0.0",
    description="Multi-Planner Maritime Typhoon Evasion Decision System",
    author="Typhoon Sim Team",
    packages=find_packages(),
    install_requires=[
        "numpy>=2.0.0",
        "matplotlib>=3.8.0",
        "pyyaml>=6.0",
        "loguru>=0.7.0",
    ],
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "typhoon-sim=main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Visualization",
    ],
)
