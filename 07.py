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
    # Exercise 7: Modeling Poverty Transitions using Markov Chains and World Bank ModelFlow

    ### Theoretical Foundations and Market Implications

    The quantitative analysis of social mobility and household transitional dynamics into extreme poverty, moderate poverty, or vulnerability states is robustly formalized using Discrete-Time Markov Chains (DTMC). A finite state space $S = \{s_1, \dots, s_n\}$ and a transition probability matrix $P$ are defined, where each component $p_{ij}$ measures the empirical probability of transitioning from one time step to the next:
    
    $$p_{ij} = P(X_{t+1} = s_j \mid X_t = s_i), \quad \sum_{j=1}^n p_{ij} = 1 \quad \forall i$$
    
    Long-term socioeconomic system behavior is obtained by calculating the steady-state or stationary distribution vector $\pi$, which satisfies the stationary equilibrium condition:
    
    $$\pi P = \pi, \quad \sum_{i=1}^n \pi_i = 1$$
    
    To integrate these microeconomic estimates with global macroeconomic projections, the World Bank uses the macro-structural modeling framework called MFMod. This modeling infrastructure is available for Python execution via the ModelFlow library (modelflow_book). Automating these models allows evaluating the impact of real macroeconomic variables on poverty transition rates for economies like Bolivia, Iraq, Pakistan, Nepal, Croatia, and Turkey, connecting GDP growth with systematic reductions in socioeconomic vulnerability.

    ### Practical Development and Computational Instructions

    - Design a synthetic database emulating longitudinal tracking of socioeconomic classifications for $5,000$ households observed over ten annual time periods.
    - Program a maximum likelihood estimator in Python to calculate transition matrix coefficients from individual discrete transitions.
    - Verify the transition matrix ergodicity using the networkx graph analysis library to check if the system is irreducible and aperiodic.
    - Analytically calculate the long-term stationary distribution via left eigenvalues and eigenvectors analysis of the transition probability matrix.
    - Conceptually integrate the modelflow_book package to load a basic MFMod model structure for an available country (e.g., Pakistan or Bolivia), simulating how a fiscal spending shock alters poverty exit probabilities.
    """)
    return


if __name__ == "__main__":
    app.run()
