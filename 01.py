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
    # Lab 1: European Options Pricing via Fourier Inversion and FFT

    **Objective:** Develop and implement advanced algorithms for pricing European financial options using Fourier inversion methods (Carr-Madan FFT and Fang-Oosterlee COS method) under different asset dynamics (Black-Scholes-Merton, Heston Stochastic Volatility, and Variance Gamma jump processes).

    ---

    ### 1. Theoretical Foundations and Market Implications

    Pricing financial options under models that overcome the constant volatility limitations of the Black-Scholes-Merton model, such as the Heston stochastic volatility model or the Variance Gamma jump model, requires using the **characteristic function** of the log-price return. Since the probability density of the asset at maturity $T$ is not usually expressed in a closed analytical form, the Carr-Madan method uses the **Fast Fourier Transform (FFT)** to substantially accelerate the numerical calculation of option prices over a wide range of strikes.

    #### 1.1 The Carr-Madan Modified Function
    The modified call option price function is expressed using a damping factor $\alpha > 0$ to ensure the function is square-integrable and to avoid singularities when the log-strike $k = \ln(K)$ tends to extreme negative values. The main equation of the modified option transform is formulated as follows:

    $$\psi_T(v) = \frac{e^{-r T} \phi_T(v - (\alpha + 1)i)}{\alpha^2 + \alpha - v^2 + i(2\alpha + 1)v}$$

    where $\phi_T$ is the characteristic function of the log-price stochastic process under the risk-neutral measure. The value of $\alpha$ must be chosen to verify the finiteness of the moment $E[S_T^{\alpha+1}] < \infty$, with a robust rule of thumb recommending a fraction of the theoretical maximum analytical bound (commonly $\alpha = 0.75$ or $\alpha = 1.1$). The final option price is obtained by solving the inverse transform:

    $$C_T(k) = \frac{e^{-\alpha k}}{\pi} \int_{0}^{\infty} \Re \left( e^{-i v k} \psi_T(v) \right) dv$$

    #### 1.2 The Fang and Oosterlee COS Method
    This calculation can be contrasted with the **Fang and Oosterlee COS method (2008)**, which replaces traditional integration with a Fourier cosine series expansion, drastically reducing the number of terms required to achieve numerical convergence. The price approximation is:

    $$C_{COS}(K) \approx e^{-r T} \sum_{k=0}^{N-1}{'} \Re \left( \phi \left( \frac{k\pi}{b - a} \right) \exp \left( i k \pi \frac{x - a}{b - a} \right) \right) V_k$$

    where $x = \ln(S_0 / K)$, the prime on the sum indicates that the $k=0$ term is multiplied by $1/2$, and $V_k$ are the analytically solved payoff coefficients for the option.

    #### 1.3 Comparative Summary of Asset Models

    Below is a comparative table of the models analyzed in this lab:

    | Feature | Black-Scholes-Merton Model | Heston Model | Variance Gamma (VG) Model |
    | :--- | :--- | :--- | :--- |
    | **Asset Dynamics** | Standard geometric diffusion | Stochastic volatility with mean reversion | Pure jump Lévy process (no diffusion) |
    | **Volatility** | Constant and strike-independent | Time-varying and correlated with return | Structured through a random time change |
    | **Characteristic Function** | Simple quadratic exponential | Complex analytical form with complex roots | Based on the Gamma / inverse normal distribution |
    | **Tail Capture** | Lognormal distribution without excess skewness | Captures dynamic skew and leptokurtosis | Excellent modeling of short-term heavy tails |
    """)
    return


if __name__ == "__main__":
    app.run()
