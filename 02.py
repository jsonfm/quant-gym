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
    # Exercise 2: Statistical Arbitrage in Asset Pairs using the Ornstein-Uhlenbeck Process and Optimal Stopping

    ### Theoretical Foundations and Market Implications

    Pairs trading arbitrage assumes the existence of a long-term equilibrium relationship between two cointegrated financial instruments. The differential or spread between both assets is modeled using the mean-reverting Ornstein-Uhlenbeck (OU) stochastic process, governed by the Stochastic Differential Equation (SDE):

    $$dX_t = \theta(\mu - X_t) dt + \sigma dW_t$$

    where $\theta$ represents the speed of mean reversion, $\mu$ represents the average long-term equilibrium level, $\sigma$ represents instantaneous volatility, and $dW_t$ is the differential of a standard Wiener process. The exact analytical discretization for a time step $\Delta t$ allows expressing the spread autoregressively:

    $$X_t = X_{t-1} e^{-\theta \Delta t} + \mu (1 - e^{-\theta \Delta t}) + \sigma \sqrt{\frac{1 - e^{-2 \theta \Delta t}}{2 \theta}} \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, 1)$$

    This equation is estimated through a linear regression $X_t = a X_{t-1} + b + \eta_t$, deriving the continuous process parameters via ordinary least squares estimators:

    $$\theta = -\frac{\ln(a)}{\Delta t}, \quad \mu = \frac{b}{1-a}, \quad \sigma = \sigma_{\eta} \sqrt{\frac{2 \theta}{1 - e^{-2 \theta \Delta t}}}$$

    Strategy optimization requires formulating an optimal stopping problem to identify entry and exit thresholds, discounting the constant transaction cost $c_s$ and applying a risk-free discount rate $r$:

    $$V(x) = \sup_{\tau \in \mathcal{T}} \mathbb{E}_x \left[ e^{-r \tau} (X_{\tau} - c_s) \mid X_0 = x \right]$$

    This approach determines an optimal entry interval above the stop-loss level to avoid executing non-viable trades under high volatility or high transaction cost conditions.

    ### Practical Development and Computational Instructions

    - Program automatic downloading of daily closing historical prices for classic cointegrated pairs, such as Chevron (CVX) and ExxonMobil (XOM) or Coca-Cola (KO) and PepsiCo (PEP), covering a minimum period of three years.
    - Estimate the hedge ratio $\beta$ using the Engle-Granger cointegration methodology to construct the spread time series: $X_t = \ln(S_{1,t}) - \beta \ln(S_{2,t})$.
    - Calibrate the OU process parameters ($\theta, \mu, \sigma$) using discrete linear regression, comparing the temporal stability of these estimates against the classic naive rolling window moving average method.
    - Simulate trading signal trajectories and evaluate total return obtained, maximum drawdowns, and the system's Sharpe ratio under different transaction cost parameterizations.
    """)
    return


if __name__ == "__main__":
    app.run()
