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
    # Exercise 6: Stochastic Macroeconometrics: Simulating the Solow-Swan Growth Model with Productivity Shocks

    ### Theoretical Foundations and Market Implications

    The Solow-Swan macroeconomic growth model formalizes the process of physical capital accumulation per capita $k_t$ and its convergence towards a long-term steady state under an aggregate production function. In its classic deterministic continuous-time version, the equation governing the dynamic behavior of capital per effective unit of labor is expressed by the nonlinear ordinary differential equation:

    $$\frac{dk_t}{dt} = s A k_t^\alpha - (g + n + \delta)k_t$$

    where:
    - $s$ is the economy's constant savings rate.
    - $A$ represents the aggregate technology or productivity level.
    - $\alpha \in (0, 1)$ represents capital elasticity concerning aggregate output.
    - $g, n, \delta$ correspond to the technological progress rate, population growth, and capital asset depreciation, respectively.

    In the steady state, the net change in capital per capita is zero ($\frac{dk_t}{dt} = 0$), defining the long-term equilibrium capital $k^*$:

    $$k^* = \left( \frac{s A}{g + n + \delta} \right)^{\frac{1}{1-\alpha}}$$

    The optimal consumption model identifies the Golden Rule savings rate ($s_{gold}$), which maximizes per capita consumption in the steady state. Incorporating technology uncertainty via independent and identically distributed (IID) productivity shocks governed by a lognormal probability distribution induces cyclical and persistent variability over real wealth variables.

    ### Practical Development and Computational Instructions

    - Calibrate the model using realistic macroeconomic parameters (e.g., $\alpha = 0.33, \delta = 0.05, g = 0.02, n = 0.01$).
    - Build a Python script solving the continuous-time deterministic trajectory, plotting the phase diagram relating capital change rate $\frac{dk_t}{dt}$ against capital levels $k$ to verify global system stability.
    - Numerically solve the optimal Golden Rule savings rate using symbolic optimization techniques with sympy and numerical optimization with scipy.optimize.
    - Implement a discrete stochastic simulation applying lognormal fluctuations with parameters $\sigma = 0.15$ and $\mu = \ln(A_0) - \frac{\sigma^2}{2}$ to project capital trajectories, plotting empirical cumulative distribution bands.
    """)
    return


if __name__ == "__main__":
    app.run()
