# Quant Gym 🏋️‍♂️📈

A collection of advanced exercises and labs designed to develop and hone quantitative finance, econometrics, and data science skills. 

These exercises are built using [marimo](https://marimo.io/), a reactive and reproducible Python notebook framework.

## 📚 Exercises

The repository contains a series of progressive exercises covering various topics in quantitative finance, from options pricing to deep reinforcement learning:

1. **[Lab 1: European Options Pricing via Fourier Inversion and FFT](01.py)**
   *Pricing European options using characteristic functions and Fast Fourier Transform.*
2. **[Exercise 2: Statistical Arbitrage in Asset Pairs using the Ornstein-Uhlenbeck Process and Optimal Stopping](02.py)**
   *Pairs trading strategies using stochastic calculus.*
3. **[Exercise 3: Portfolio Risk Management using Multivariate Copulas, VaR, CVaR, and Monte Carlo Simulation](03.py)**
   *Advanced risk metric calculations and dependency modeling.*
4. **[Exercise 4: Bayesian Portfolio Optimization via the Black-Litterman Model](04.py)**
   *Incorporating subjective views into mean-variance optimization.*
5. **[Exercise 5: Non-Linear Yield Curve Modeling using Autoencoders vs. PCA](05.py)**
   *Comparing traditional dimensionality reduction with deep learning for yield curves.*
6. **[Exercise 6: Stochastic Macroeconometrics: Simulating the Solow-Swan Growth Model with Productivity Shocks](06.py)**
   *Macroeconomic modeling with stochastic differential equations.*
7. **[Exercise 7: Modeling Poverty Transitions using Markov Chains and World Bank ModelFlow](07.py)**
   *Development economics modeling using transition matrices.*
8. **[Exercise 8: Development Econometrics and Global Inequality using World Bank PIP API](08.py)**
   *Analyzing global inequality data programmatically.*
9. **[Exercise 9: Artificial Intelligence in Portfolio Management: Deep Reinforcement Learning (DRL)](09.py)**
   *Applying modern AI techniques to dynamic portfolio allocation.*
10. **[Exercise 10: Stochastic Decision Theory and Capital Management in Betting and Predictive Markets](10.py)**
    *Kelly criterion, utility theory, and optimal bet sizing.*

## 🚀 Getting Started

### Prerequisites

Ensure you have Python installed (preferably Python 3.9+). It is recommended to use a virtual environment.

### Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd quant-gym
   ```

2. Install the required dependencies. At a minimum, you will need `marimo` and standard quantitative libraries:
   ```bash
   pip install marimo numpy pandas scipy matplotlib
   ```
   *(Note: Some advanced exercises may require additional libraries like `torch` or `statsmodels`)*

### How to Run

Since these exercises are built with `marimo`, you can run or edit them interactively in your browser.

To open an exercise in **edit mode**:
```bash
marimo edit 01.py
```

To run an exercise as a **standalone web app**:
```bash
marimo run 01.py
```

## 🛠️ Technologies Used

* **Python**: Core programming language.
* **[marimo](https://marimo.io/)**: Reactive notebook environment.
* **Quantitative Libraries**: `numpy`, `pandas`, `scipy`, `statsmodels`, `torch`, etc.
