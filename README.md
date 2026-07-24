# 🌪️ Typhoon Sim — Multi-Planner Maritime Typhoon Evasion System

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A modular simulation framework for evaluating autonomous maritime path-planning algorithms under dynamic tropical cyclone risk fields. Implements **Strategy Pattern** architecture for pluggable planners and **Holland parametric wind-field** modelling.

---

## ✨ Features

- **3 planning algorithms** with unified interface
  - **Improved DWA** — Dynamic Window Approach with adaptive safety weights (Fox et al., 1997)
  - **APF** — Artificial Potential Field gradient descent (Khatib, 1986)
  - **Hybrid** — APF-to-DWA transition strategy for exploration/exploitation trade-off
- **Holland parametric typhoon model** (Holland, 1980; Jelesnianski, 1965)
  - Asymmetric wind-field with B-shape parameter
  - Time-varying intensity and radius
- **Second-order Norrbin ship kinematics** with acceleration/angular-acceleration clamping
- **Quantitative benchmarking**: path length, efficiency ratio, max/mean risk exposure, arrival status
- **Side-by-side comparison** visualization (static + animated)
- **YAML-driven configuration** — zero hard-coded parameters
- **Structured logging** via loguru

---

## 📦 Installation

```bash
git clone <repo-url>
cd Typhoon
pip install -r requirements.txt
```

## 🚀 Quick Start

```bash
# Single planner (DWA), animated
python main.py

# Compare all three planners
python main.py --planners all

# Static overlay plot, save to file
python main.py --planners all --mode static --output comparison.png

# All planners, no display window
python main.py --planners all --no-show
```

## 🧪 Run Tests

```bash
python -m pytest tests/ -v
```

## 🏗️ Architecture

```
typhoon_sim/
├── core/           # Ship kinematics, Holland typhoon, env orchestrator
├── planners/       # Strategy-pattern planner interface + 3 implementations
├── utils/          # YAML config loader, metrics, structured logging
└── visualization/  # Multi-subplot comparative renderer
```

## 📊 Sample Output

```
================================================================================
  SIMULATION REPORT — Multi-Planner Benchmark
================================================================================
Planner                   Arrived    Path(m) Efficiency  MaxRisk   Time(s)
--------------------------------------------------------------------------------
DWA                            YES      21.34      0.842     12.3      18.5
APF                            YES      19.87      0.905     45.1      17.2
Hybrid(APF->DWA)               YES      20.15      0.892     15.7      18.1
================================================================================
```

## 📚 References

- Fox, D., Burgard, W., & Thrun, S. (1997). The Dynamic Window Approach to Collision Avoidance. *IEEE Robotics & Automation Magazine*.
- Khatib, O. (1986). Real-Time Obstacle Avoidance for Manipulators and Mobile Robots. *IJRR*.
- Holland, G. J. (1980). An Analytic Model of the Wind and Pressure Profiles in Hurricanes. *Monthly Weather Review*.
- Jelesnianski, C. P. (1965). A Numerical Calculation of Storm Tides. *Monthly Weather Review*.

## 📄 License

MIT
