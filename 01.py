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


@app.cell
def _():
    from dataclasses import dataclass

    import numpy as np
    import pandas as pd
    from scipy.stats import norm

    return dataclass, norm, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Market Context (What the inputs mean)

    We start with four core market quantities:

    - **Spot price** $S_0$: the asset price *today*. It is quoted in currency units (for example, around \$100 means one share costs about 100 currency units).
    - **Risk-free rate** $r$: continuously compounded annual interest rate. In many developed markets, a typical range is roughly $1\%-5\%$ (but this changes over time and by country).
    - **Dividend yield** $q$: continuous annual cash yield paid by the asset. For broad equities, many names are near $0\%-4\%$, while non-dividend growth stocks are often close to $0\%$.
    - **Volatility** $\sigma$: annualized standard deviation of log-returns. As a rough guide, $\sigma \approx 10\%-20\%$ is common for mature large-cap equities, while stressed/high-growth assets can sit around $30\%-60\%+$.

    In this lab, these values are grouped into a single `LabMarketContext` object.
    """)
    return


@app.cell
def _(dataclass):
    @dataclass(frozen=True)
    class LabMarketContext:
        spot: float = 100.0
        rate: float = 0.03
        dividend_yield: float = 0.0
        sigma: float = 0.2

        def __post_init__(self) -> None:
            if self.spot <= 0:
                raise ValueError("spot must be positive")
            if self.sigma < 0:
                raise ValueError("sigma must be non-negative")

    DEFAULT_LAB_MARKET_CONTEXT = LabMarketContext()
    return DEFAULT_LAB_MARKET_CONTEXT, LabMarketContext


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Strike and Maturity Grids

    - **Strike** $K$: price at which the option can be exercised. Practitioners often reason in **moneyness** $K/S_0$; a common modeling window is around $0.8$ to $1.2$ (we use a wider $0.7$ to $1.3$ grid for learning).
    - **Maturity** $T$: time-to-expiration in years. Typical listed options can range from about 1 week to 1-2 years (sometimes longer for LEAPS).

    We generate:
    - a strike grid around spot using moneyness ($K / S_0$), and
    - a maturity grid by converting day counts to year fractions.

    Why we often use logs:
    - $\log(K/S_0)$ (or $\log(S_0/K)$) is dimensionless and centered around 0 at-the-money.
    - Log scale treats symmetric percentage moves more naturally (e.g., up/down in relative terms).
    - Many option models are built on log-prices/log-returns, so formulas and characteristic functions become cleaner.
    """)
    return


@app.cell
def _(np):
    def get_lab_strikes(
        spot: float,
        lower_moneyness: float = 0.7,
        upper_moneyness: float = 1.3,
        n_strikes: int = 31,
    ) -> np.ndarray:
        """Create a strike grid around spot using moneyness bounds."""
        if n_strikes < 3:
            raise ValueError("n_strikes must be >= 3")
        if lower_moneyness <= 0 or upper_moneyness <= lower_moneyness:
            raise ValueError("Invalid moneyness bounds")
        return np.linspace(lower_moneyness * spot, upper_moneyness * spot, n_strikes)

    def get_lab_maturities(
        days: tuple[int, ...] = (30, 60, 90, 180, 365),
    ) -> np.ndarray:
        """Convert a list of day-count maturities into year fractions."""
        day_array = np.array(days, dtype=float)
        if np.any(day_array <= 0):
            raise ValueError("All maturities must be positive day counts")
        return day_array / 365.0

    return get_lab_maturities, get_lab_strikes


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Baseline Pricing Formula (Black-Scholes-Merton)

    For a European call option, the analytical benchmark is:

    $$
    C = S_0 e^{-qT} N(d_1) - K e^{-rT} N(d_2)
    $$

    with

    $$
    d_1 = \frac{\ln(S_0/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},
    \qquad
    d_2 = d_1 - \sigma\sqrt{T}.
    $$

    Intuition for the $\ln(S_0/K)$ term: it measures how far spot is from strike in relative (percentage-like) terms, which is more stable and mathematically convenient than raw price differences.
    """)
    return


@app.cell
def _(norm, np):
    def black_scholes_call(
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        dividend_yield: float = 0.0,
    ) -> float:
        """Black-Scholes-Merton call price under continuous dividend yield."""
        if maturity <= 0:
            return max(spot - strike, 0.0)
        if sigma <= 0:
            forward = spot * np.exp((rate - dividend_yield) * maturity)
            return np.exp(-rate * maturity) * max(forward - strike, 0.0)

        vol_sqrt_t = sigma * np.sqrt(maturity)
        d1 = (
            np.log(spot / strike) + (rate - dividend_yield + 0.5 * sigma**2) * maturity
        ) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        discounted_spot = np.exp(-dividend_yield * maturity) * spot
        discounted_strike = np.exp(-rate * maturity) * strike
        return discounted_spot * norm.cdf(d1) - discounted_strike * norm.cdf(d2)

    return (black_scholes_call,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Synthetic Option Dataset

    Before implementing FFT/COS pricing, we create a synthetic option surface:

    - implied volatility has a simple **smile** in log-moneyness $\log(K/S_0)$,
    - volatility can increase with maturity (term structure),
    - prices are then generated using Black-Scholes.
    """)
    return


@app.cell
def _(
    DEFAULT_LAB_MARKET_CONTEXT,
    LabMarketContext,
    black_scholes_call,
    get_lab_maturities,
    get_lab_strikes,
    np,
    pd,
):
    def build_synthetic_option_data(
        context: LabMarketContext = DEFAULT_LAB_MARKET_CONTEXT,
        strikes: np.ndarray | None = None,
        maturities: np.ndarray | None = None,
        smile_strength: float = 0.2,
        term_structure_slope: float = 0.02,
    ) -> pd.DataFrame:
        """Generate synthetic option quotes to test FFT/COS pricing pipelines."""
        spot = context.spot
        rate = context.rate
        dividend_yield = context.dividend_yield
        base_sigma = context.sigma

        strike_grid = strikes if strikes is not None else get_lab_strikes(spot=spot)
        maturity_grid = maturities if maturities is not None else get_lab_maturities()

        rows: list[dict[str, float]] = []
        for maturity in maturity_grid:
            for strike in strike_grid:
                log_moneyness = np.log(strike / spot)
                implied_vol = max(
                    0.05,
                    base_sigma
                    + term_structure_slope * np.sqrt(maturity)
                    + smile_strength * log_moneyness**2,
                )
                call_price = black_scholes_call(
                    spot=spot,
                    strike=float(strike),
                    maturity=float(maturity),
                    rate=rate,
                    sigma=float(implied_vol),
                    dividend_yield=dividend_yield,
                )
                rows.append(
                    {
                        "spot": spot,
                        "strike": float(strike),
                        "maturity": float(maturity),
                        "rate": rate,
                        "dividend_yield": dividend_yield,
                        "log_moneyness": float(log_moneyness),
                        "implied_vol": float(implied_vol),
                        "call_price": float(call_price),
                    }
                )

        return (
            pd.DataFrame(rows)
            .sort_values(["maturity", "strike"])
            .reset_index(drop=True)
        )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Quality Checks for the Synthetic Surface

    Before using numerical Fourier methods, it helps to sanity-check the generated option surface:

    - **Strike monotonicity (fixed maturity):** call prices should be non-increasing with strike.
    - **Maturity monotonicity (fixed strike):** call prices should be non-decreasing with maturity.
    - **No-arbitrage bounds:** each call should satisfy
      $\max(S_0e^{-qT} - Ke^{-rT}, 0) \le C \le S_0e^{-qT}$.

    These checks are practical diagnostics; with finite grids and floating-point arithmetic,
    we allow a small tolerance.
    """)
    return


@app.cell
def _(np, pd):
    def validate_option_surface(
        quotes: pd.DataFrame,
        tolerance: float = 1e-8,
    ) -> dict[str, object]:
        """Validate basic no-arbitrage and shape constraints on a call surface."""
        required_cols = {
            "spot",
            "strike",
            "maturity",
            "rate",
            "dividend_yield",
            "call_price",
        }
        missing = required_cols.difference(quotes.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df = quotes.sort_values(["maturity", "strike"]).reset_index(drop=True).copy()
        lower_bound = np.maximum(
            df["spot"] * np.exp(-df["dividend_yield"] * df["maturity"])
            - df["strike"] * np.exp(-df["rate"] * df["maturity"]),
            0.0,
        )
        upper_bound = df["spot"] * np.exp(-df["dividend_yield"] * df["maturity"])

        df["below_lower_bound"] = df["call_price"] < (lower_bound - tolerance)
        df["above_upper_bound"] = df["call_price"] > (upper_bound + tolerance)

        strike_violations = 0
        for _, group in df.groupby("maturity"):
            # Calls should not increase as strike increases.
            price_diffs = np.diff(group["call_price"].to_numpy())
            strike_violations += int(np.sum(price_diffs > tolerance))

        maturity_violations = 0
        for _, group in df.groupby("strike"):
            # Calls should not decrease as maturity increases.
            price_diffs = np.diff(group.sort_values("maturity")["call_price"].to_numpy())
            maturity_violations += int(np.sum(price_diffs < -tolerance))

        bounds_violations = int(df["below_lower_bound"].sum() + df["above_upper_bound"].sum())

        return {
            "is_valid": (
                strike_violations == 0
                and maturity_violations == 0
                and bounds_violations == 0
            ),
            "strike_monotonicity_violations": strike_violations,
            "maturity_monotonicity_violations": maturity_violations,
            "bound_violations": bounds_violations,
            "total_quotes": int(len(df)),
            "invalid_rows": df[df["below_lower_bound"] | df["above_upper_bound"]],
        }

    return (validate_option_surface,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Black-Scholes Characteristic Function and Fourier Pricing

    We now add:

    1. `bsm_characteristic_fn`: characteristic function of $\log(S_T)$ under risk-neutral BSM,
    2. `carr_madan_fft_prices`: Carr-Madan FFT inversion for a strike vector,
    3. `cos_call_prices_bsm`: Fang-Oosterlee COS approximation for a strike vector.

    We then compare both numerical prices against the analytical Black-Scholes benchmark.
    """)
    return


@app.cell
def _(DEFAULT_LAB_MARKET_CONTEXT, LabMarketContext, np):
    def bsm_characteristic_fn(
        u: np.ndarray | complex,
        maturity: float,
        context: LabMarketContext = DEFAULT_LAB_MARKET_CONTEXT,
    ) -> np.ndarray | complex:
        """Characteristic function of log-price ln(S_T) under Black-Scholes."""
        if maturity < 0:
            raise ValueError("maturity must be non-negative")

        u_arr = np.asarray(u, dtype=complex)
        mu = np.log(context.spot) + (
            context.rate - context.dividend_yield - 0.5 * context.sigma**2
        ) * maturity
        variance = context.sigma**2 * maturity
        return np.exp(1j * u_arr * mu - 0.5 * variance * u_arr**2)

    return (bsm_characteristic_fn,)


@app.cell
def _(DEFAULT_LAB_MARKET_CONTEXT, LabMarketContext, bsm_characteristic_fn, np):
    def carr_madan_fft_prices(
        strikes: np.ndarray,
        maturity: float,
        context: LabMarketContext = DEFAULT_LAB_MARKET_CONTEXT,
        alpha: float = 1.25,
        n_fft: int = 2**12,
        eta: float = 0.25,
    ) -> np.ndarray:
        """
        Price European calls over multiple strikes via Carr-Madan FFT.

        Notes:
        - alpha damps the call transform to make inversion well-behaved.
        - n_fft and eta set the frequency/log-strike resolution trade-off.
        """
        if maturity < 0:
            raise ValueError("maturity must be non-negative")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if n_fft <= 0 or (n_fft & (n_fft - 1)) != 0:
            raise ValueError("n_fft must be a positive power of 2")
        if eta <= 0:
            raise ValueError("eta must be positive")

        strike_grid = np.asarray(strikes, dtype=float)
        if np.any(strike_grid <= 0):
            raise ValueError("all strikes must be positive")
        if maturity == 0:
            return np.maximum(context.spot - strike_grid, 0.0)

        v = eta * np.arange(n_fft, dtype=float)
        denominator = alpha**2 + alpha - v**2 + 1j * (2.0 * alpha + 1.0) * v
        shifted_u = v - 1j * (alpha + 1.0)
        psi = np.exp(-context.rate * maturity) * bsm_characteristic_fn(
            shifted_u, maturity, context
        ) / denominator

        # Simpson weights improve quadrature accuracy on the frequency grid.
        weights = np.ones(n_fft, dtype=float)
        weights[0] = 1.0
        weights[1::2] = 4.0
        weights[2:-1:2] = 2.0
        weights /= 3.0

        delta_k = 2.0 * np.pi / (n_fft * eta)
        b = 0.5 * n_fft * delta_k
        k_grid = -b + delta_k * np.arange(n_fft, dtype=float)

        fft_input = np.exp(1j * b * v) * psi * eta * weights
        fft_output = np.fft.fft(fft_input)
        call_grid = np.exp(-alpha * k_grid) * np.real(fft_output) / np.pi
        call_grid = np.maximum(call_grid, 0.0)

        k_target = np.log(strike_grid)
        # Linear interpolation maps FFT prices back to requested strikes.
        prices = np.interp(k_target, k_grid, call_grid)
        return prices

    return (carr_madan_fft_prices,)


@app.cell
def _(DEFAULT_LAB_MARKET_CONTEXT, LabMarketContext, np):
    def _chi_k(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
        beta = k * np.pi / (b - a)
        exp_c = np.exp(c)
        exp_d = np.exp(d)

        cos_term = np.cos(beta * (d - a)) * exp_d - np.cos(beta * (c - a)) * exp_c
        sin_term = np.sin(beta * (d - a)) * exp_d - np.sin(beta * (c - a)) * exp_c
        return (cos_term + beta * sin_term) / (1.0 + beta**2)

    def _psi_k(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
        beta = k * np.pi / (b - a)
        psi = np.zeros_like(beta, dtype=float)
        psi[0] = d - c
        psi[1:] = (
            np.sin(beta[1:] * (d - a)) - np.sin(beta[1:] * (c - a))
        ) * (b - a) / (k[1:] * np.pi)
        return psi

    def cos_call_prices_bsm(
        strikes: np.ndarray,
        maturity: float,
        context: LabMarketContext = DEFAULT_LAB_MARKET_CONTEXT,
        n_terms: int = 256,
        truncation_width: float = 10.0,
    ) -> np.ndarray:
        """Price European calls via the Fang-Oosterlee COS method under BSM."""
        if maturity < 0:
            raise ValueError("maturity must be non-negative")
        if n_terms < 8:
            raise ValueError("n_terms must be >= 8")
        if truncation_width <= 0:
            raise ValueError("truncation_width must be positive")

        strike_grid = np.asarray(strikes, dtype=float)
        if np.any(strike_grid <= 0):
            raise ValueError("all strikes must be positive")
        if maturity == 0:
            return np.maximum(context.spot - strike_grid, 0.0)

        prices = np.zeros_like(strike_grid, dtype=float)
        k_idx = np.arange(n_terms, dtype=float)

        for i, strike in enumerate(strike_grid):
            x = np.log(context.spot / strike)
            c1 = x + (context.rate - context.dividend_yield - 0.5 * context.sigma**2) * maturity
            c2 = context.sigma**2 * maturity
            a = c1 - truncation_width * np.sqrt(c2)
            b = c1 + truncation_width * np.sqrt(c2)

            u = k_idx * np.pi / (b - a)
            phi_y = np.exp(1j * u * c1 - 0.5 * c2 * u**2)
            basis_shift = np.exp(-1j * u * a)

            chi = _chi_k(k_idx, a, b, 0.0, b)
            psi = _psi_k(k_idx, a, b, 0.0, b)
            payoff_coeffs = 2.0 * (chi - psi) / (b - a)

            # Prime sum convention: first cosine coefficient weighted by 1/2.
            payoff_coeffs[0] *= 0.5
            series = np.real(phi_y * basis_shift) * payoff_coeffs
            prices[i] = strike * np.exp(-context.rate * maturity) * np.sum(series)

        return np.maximum(prices, 0.0)

    return (cos_call_prices_bsm,)


@app.cell
def _(
    DEFAULT_LAB_MARKET_CONTEXT,
    LabMarketContext,
    black_scholes_call,
    carr_madan_fft_prices,
    cos_call_prices_bsm,
    np,
    pd,
):
    from time import perf_counter

    def compare_bsm_pricers(
        strikes: np.ndarray,
        maturities: np.ndarray,
        context: LabMarketContext = DEFAULT_LAB_MARKET_CONTEXT,
    ) -> pd.DataFrame:
        """
        Compare analytical BSM prices versus FFT and COS numerical methods.

        Returns one row per (maturity, strike) including absolute errors.
        """
        strike_grid = np.asarray(strikes, dtype=float)
        maturity_grid = np.asarray(maturities, dtype=float)

        rows: list[dict[str, float]] = []
        for maturity in maturity_grid:
            analytic = np.array(
                [
                    black_scholes_call(
                        spot=context.spot,
                        strike=float(strike),
                        maturity=float(maturity),
                        rate=context.rate,
                        sigma=context.sigma,
                        dividend_yield=context.dividend_yield,
                    )
                    for strike in strike_grid
                ],
                dtype=float,
            )

            t0 = perf_counter()
            fft_prices = carr_madan_fft_prices(
                strikes=strike_grid,
                maturity=float(maturity),
                context=context,
            )
            fft_runtime_ms = 1e3 * (perf_counter() - t0)

            t1 = perf_counter()
            cos_prices = cos_call_prices_bsm(
                strikes=strike_grid,
                maturity=float(maturity),
                context=context,
            )
            cos_runtime_ms = 1e3 * (perf_counter() - t1)

            for idx, strike in enumerate(strike_grid):
                rows.append(
                    {
                        "maturity": float(maturity),
                        "strike": float(strike),
                        "bsm_analytic": float(analytic[idx]),
                        "fft_price": float(fft_prices[idx]),
                        "cos_price": float(cos_prices[idx]),
                        "abs_err_fft": float(abs(fft_prices[idx] - analytic[idx])),
                        "abs_err_cos": float(abs(cos_prices[idx] - analytic[idx])),
                        "fft_runtime_ms": float(fft_runtime_ms),
                        "cos_runtime_ms": float(cos_runtime_ms),
                    }
                )

        return pd.DataFrame(rows).sort_values(["maturity", "strike"]).reset_index(drop=True)

    return (compare_bsm_pricers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Suggested Usage

    Try running this sequence in the notebook:

    1. Build synthetic data with `build_synthetic_option_data()`
    2. Validate it with `validate_option_surface(...)`
    3. Build a benchmark table with `compare_bsm_pricers(...)`

    Example:

    - `quotes = build_synthetic_option_data()`
    - `validate_option_surface(quotes)`
    - `bench = compare_bsm_pricers(get_lab_strikes(100.0), get_lab_maturities())`
    - `bench.groupby("maturity")[["abs_err_fft", "abs_err_cos"]].mean()`
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt

    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Automated Benchmark View

    The cells below run the full comparison and produce:

    - mean absolute pricing error by maturity, and
    - runtime comparison by maturity.

    This gives a quick read on both **accuracy** and **speed** for FFT vs COS.
    """)
    return


@app.cell
def _(
    compare_bsm_pricers,
    get_lab_maturities,
    get_lab_strikes,
    validate_option_surface,
):
    N_STRIKES = 256
    benchmark_strikes = get_lab_strikes(spot=100.0, lower_moneyness=0.7, upper_moneyness=1.3, n_strikes=N_STRIKES)
    benchmark_maturities = get_lab_maturities(days=(30, 60, 90, 180, 365, 540, 730))

    bench = compare_bsm_pricers(
        strikes=benchmark_strikes,
        maturities=benchmark_maturities,
    )

    error_summary = (
        bench.groupby("maturity", as_index=False)[["abs_err_fft", "abs_err_cos"]]
        .mean()
        .rename(
            columns={
                "abs_err_fft": "mean_abs_err_fft",
                "abs_err_cos": "mean_abs_err_cos",
            }
        )
    )

    runtime_summary = (
        bench.groupby("maturity", as_index=False)[["fft_runtime_ms", "cos_runtime_ms"]]
        .mean()
    )

    # Build a synthetic-style surface view so we can reuse the validator directly.
    validation_df = bench.rename(columns={"bsm_analytic": "call_price"}).copy()
    validation_df["spot"] = 100.0
    validation_df["rate"] = 0.03
    validation_df["dividend_yield"] = 0.0
    surface_check = validate_option_surface(
        validation_df[["spot", "strike", "maturity", "rate", "dividend_yield", "call_price"]]
    )
    return bench, error_summary, runtime_summary, surface_check


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Surface Validation Diagnostics

    Quick diagnostic output from `validate_option_surface(...)` on the benchmark surface.
    """)
    return


@app.cell
def _(surface_check):
    surface_check
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean Absolute Error by Maturity
    """)
    return


@app.cell
def _(error_summary):
    error_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Runtime Summary by Maturity
    """)
    return


@app.cell
def _(runtime_summary):
    runtime_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Plot 1: Absolute Pricing Error vs Strike
    """)
    return


@app.cell
def _(bench, plt):
    fig_err, ax_err = plt.subplots(figsize=(9, 4))
    for maturity, group in bench.groupby("maturity"):
        ax_err.plot(
            group["strike"],
            group["abs_err_fft"],
            linestyle="-",
            linewidth=1.3,
            alpha=0.85,
            label=f"FFT T={maturity:.2f}",
        )
        ax_err.plot(
            group["strike"],
            group["abs_err_cos"],
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            label=f"COS T={maturity:.2f}",
        )

    ax_err.set_title("Absolute Pricing Error vs Strike")
    ax_err.set_xlabel("Strike")
    ax_err.set_ylabel("Absolute Error")
    ax_err.grid(alpha=0.2)
    ax_err.legend(ncol=2, fontsize=8)
    fig_err.tight_layout()
    fig_err
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Plot 2: Runtime by Maturity
    """)
    return


@app.cell
def _(plt, runtime_summary):
    fig_rt, ax_rt = plt.subplots(figsize=(8, 4))
    ax_rt.plot(
        runtime_summary["maturity"],
        runtime_summary["fft_runtime_ms"],
        marker="o",
        linewidth=1.6,
        label="FFT runtime (ms)",
    )
    ax_rt.plot(
        runtime_summary["maturity"],
        runtime_summary["cos_runtime_ms"],
        marker="s",
        linewidth=1.6,
        label="COS runtime (ms)",
    )
    ax_rt.set_title("Runtime by Maturity")
    ax_rt.set_xlabel("Maturity (years)")
    ax_rt.set_ylabel("Runtime (ms)")
    ax_rt.grid(alpha=0.2)
    ax_rt.legend()
    fig_rt.tight_layout()
    fig_rt
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### One-Line Takeaway
    """)
    return


@app.cell
def _(error_summary, mo, runtime_summary):
    avg_fft_error = float(error_summary["mean_abs_err_fft"].mean())
    avg_cos_error = float(error_summary["mean_abs_err_cos"].mean())
    avg_fft_runtime = float(runtime_summary["fft_runtime_ms"].mean())
    avg_cos_runtime = float(runtime_summary["cos_runtime_ms"].mean())

    faster_method = "FFT" if avg_fft_runtime < avg_cos_runtime else "COS"
    lower_error_method = "FFT" if avg_fft_error < avg_cos_error else "COS"

    mo.md(
        f"""
    **Average absolute error:** FFT = {avg_fft_error:.3e}, COS = {avg_cos_error:.3e}  
    **Average runtime:** FFT = {avg_fft_runtime:.2f} ms, COS = {avg_cos_runtime:.2f} ms  
    On this configuration, **{faster_method}** is faster and **{lower_error_method}** is more accurate.
    """
    )
    return


if __name__ == "__main__":
    app.run()
