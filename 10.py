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
    # Exercise 10: Stochastic Decision Theory and Capital Management in Betting and Predictive Markets

    ### Theoretical Foundations and Market Implications

    Decision making under uncertainty in competitive sequential environments, such as sports betting, predictive contract markets, or leveraged trading position sizing, requires a systematic method to maximize long-term geometric capital growth. The Kelly Criterion provides the optimal a priori capital allocation fraction to avoid statistical ruin and accelerate wealth accumulation in scenarios with positive mathematical expectancy.

    For a binary event with win probability $p$, loss probability $q = 1-p$, and where market payouts offer a net profit ratio of $b$ to 1 per unit bet, the optimal Kelly fraction of capital to risk is formulated as:

    $$f^* = \frac{b p - q}{b}$$

    If an investor systematically risks a proportion higher than $f^*$, ruin probability converges asymptotically to unity due to variance and the negative inertia of geometric returns. Analyzing these trajectories requires Monte Carlo simulating thousands of temporal paths contrasting pure rule performance against practical fractional Kelly variations (risking a percentage of the calculated fraction, like $\frac{1}{2} f^*$) to cushion extreme volatility and mitigate risk from imprecise implied market probability estimates.

    | Allocation Strategy | Expected Growth | Capital Volatility | Long-Term Ruin Probability |
    | :--- | :--- | :--- | :--- |
    | **Pure Kelly ($f^*$)** | Theoretical logarithmic growth maximum | Very high (subject to severe short-term drawdowns) | Converges theoretically to zero under absolute parameter precision |
    | **Fractional Kelly ($0.5 f^*$)** | Moderately high ($75\%$ of Kelly growth) | Substantially reduced ($50\%$ less balance volatility) | Practically nil (offers wide safety margin against flawed estimates) |
    | **Constant Fixed Bet** | Linear and suboptimal long-term | Constant and predictable | High in losing streaks if initial bet size is disproportionate |
    | **Overbetting ($> f^*$)** | Negative long-term (destructive growth) | Extremely high | Tends asymptotically to complete account ruin |

    ### Practical Development and Computational Instructions

    - Develop a stochastic simulator in Python modeling a temporal sequence of $1,000$ independent betting events with $55\%$ win probability ($p = 0.55$) and a one-to-one net return ($b = 1.0$).
    - Analytically estimate the theoretical optimal Kelly fraction for this market calibration.
    - Implement a Monte Carlo simulation composed of $5,000$ individual wealth trajectory realizations comparing four alternative capital management policies: Pure Kelly, Half Kelly, fixed bet, and overbetting.
    - Plot cumulative wealth sample trajectories and compute empirical ruin probability (defined as initial balance drops exceeding $90\%$).
    - Statistically analyze the terminal wealth distribution to conclusively demonstrate why maximizing logarithmic utility is the optimal approach for capital control in scenarios involving repeated decisions over time.
    """)
    return


if __name__ == "__main__":
    app.run()
