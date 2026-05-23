import marimo

__generated_with = "0.23.8"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exercise 9: Artificial Intelligence in Portfolio Management: Deep Reinforcement Learning (DRL)

    ### Theoretical Foundations and Market Implications

    Traditional portfolio optimization often ignores recurring transaction costs and the temporal dynamics of continuous rebalancing under changing market conditions. Deep Reinforcement Learning (DRL) reframes asset management as a continuous Markov Decision Process (MDP) where an intelligent agent learns optimal capital allocation policies by interacting with a market simulator.

    The mathematical architecture of the MDP is modeled through the following basic components:

    - **State Vector ($S_t$)**: Tensor unifying local features and technical trend indicators of assets (RSI, MACD, exponential moving averages) with prior time step portfolio weight allocation data $w_{t-1}$.
    - **Action Vector ($a_t$)**: Optimal continuous and constrained weighting distribution on the portfolio frontier, such that $\sum_{i=1}^d w_{i,t} = 1$ with $w_{i,t} \ge 0$ (under a no short-selling constraint).
    - **Reward ($R_t$)**: Objective function designed to incentivize volatility-adjusted excess return, penalize rebalancing transaction costs, and punish extreme cumulative losses or conditional value at risk (CVaR):

    $$R_t = r_t - \lambda_1 TC_t + \lambda_2 SR_t - \lambda_3 \text{CVaR}_t - \lambda_4 \text{Drawdown}_t$$

    The agent optimizes its neural network parameters using the stochastic policy gradient PPO algorithm (stable, trust-region based via clipping factor $\epsilon$) or SAC algorithm (based on joint maximization of expected reward and policy entropy promoting better allocation exploration).

    ### Practical Development and Computational Instructions

    - Capture daily prices and volume indicators for a ten-asset set from the S&P 500 index over a five-year horizon using `yfinance`.
    - Program a simulation environment following `gymnasium.Env` standards normalizing asset input technical features via min-max scaling.
    - Integrate the `stable-baselines3` library to compile and run PPO and SAC DRL control algorithms.
    - Simulate agent training under a parameterized transaction cost rate of $0.15\%$ per trade.
    - Contrast Sharpe ratio and cumulative total return of the neural policy versus allocations from classic mean-variance portfolios and Hierarchical Risk Parity (HRP) heuristics.

    ### DRL Algorithm / Benchmark

    | DRL Algorithm / Benchmark | Learning Type | Convergence Stability | Continuous Action Handling |
    | :--- | :--- | :--- | :--- |
    | **PPO (Proximal Policy Optimization)** | On-policy gradient | High (avoids drastic policy changes via gradient clipping) | Excellent (suitable for continuous portfolio weights) |
    | **SAC (Soft Actor-Critic)** | Off-policy actor-critic | Medium (sensitive to entropy temp hyperparameters) | Excellent (maximizes entropy improving space exploration) |
    | **Mean-Variance Optimization (MVO)** | Linear quadratic optimization | Low (highly sensitive to flawed return estimates) | Analytical direct deterministic |
    | **Hierarchical Risk Parity (HRP)** | Correlative clustering | High (independent of expected return estimates) | Based on asset covariance structure |
    """)
    return


if __name__ == "__main__":
    app.run()
