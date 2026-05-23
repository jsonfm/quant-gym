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
    # Exercise 4: Bayesian Portfolio Optimization via the Black-Litterman Model

    ### Theoretical Foundations and Market Implications

    Markowitz mean-variance optimization suffers from numerical instability phenomena, where marginal variations in return expectations lead to drastic and impractical portfolio reconfigurations. The Black-Litterman model solves this drawback through a Bayesian updating approach that consistently combines the market efficiency hypothesis with the portfolio manager's subjective and analytical views.

    The process begins by defining a neutral equilibrium prior based on implied market returns $\Pi$, which is calculated via inverse optimization using the market risk aversion parameter $\delta$:

    $$\Pi = \delta \Sigma w_{mkt}$$

    From there, $K$ investor views mapped by the selection matrix $P$ (dimension $K \times N$), the subjective return vector $Q$ ($K \times 1$), and the covariance matrix of uncertainty associated with the views $\Omega$ are introduced. The adjusted expected returns are calculated according to the classic model formula:

    $$E(R) = \left[ (\tau \Sigma)^{-1} + P^T \Omega^{-1} P \right]^{-1} \left[ (\tau \Sigma)^{-1} \Pi + P^T \Omega^{-1} Q \right]$$

    where $\tau$ is a calibration scalar for prior uncertainty. Bayesian modeling can incorporate alternative agnostic prior structures like the constant Sharpe hypothesis for all assets or equating Treynor ratios based on CAPM, diversifying starting assumptions under economic stress scenarios.

    | Bayesian Element | Financial Representation | Dimensions / Type | Estimation Sources and Heuristics |
    | :--- | :--- | :--- | :--- |
    | Prior $\Pi$ | Neutral equilibrium market return | Vector $N \times 1$ | Derived via market capitalization distribution ($w_{mkt}$) |
    | Views $Q$ | Estimated absolute or relative returns | Vector $K \times 1$ | Based on fundamental/technical analysis or econometric forecasts |
    | Uncertainty $\Omega$ | Variance or manager's confidence in views | Diagonal Matrix $K \times K$ | Estimated via Idzorek's method or proportional to prior variance ($\tau P \Sigma P^T$) |
    | Scalar $\tau$ | Relative weight assigned to prior uncertainty | Continuous Scalar | Generally set in a narrow range (e.g., $0.01$ to $0.05$) |

    ### Practical Development and Computational Instructions

    - Select a sample of five large-cap tech stocks (e.g., AAPL, MSFT, GOOG, AMZN, TSLA).
    - Extract their current market capitalizations and calculate the market equilibrium weight vector $w_{mkt}$ to deduce the prior $\Pi$.
    - Estimate the historical covariance matrix of assets $\Sigma$ by analyzing daily data obtained from yfinance.
    - Formulate one absolute view on an asset and one relative return view between two assets, rigorously constructing matrices $P$ and $Q$.
    - Implement the Black-Litterman model using the pypfopt library or through explicit matrix programming.
    - Generate a comparative chart evaluating the classic Markowitz efficient frontier against the efficient frontier derived from the Black-Litterman model, analyzing diversification levels of the resulting weights.
    """)
    return


if __name__ == "__main__":
    app.run()
