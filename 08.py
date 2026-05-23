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
    # Exercise 8: Development Econometrics and Global Inequality using World Bank PIP API

    ### Theoretical Foundations and Market Implications

    The quantitative evaluation of material well-being and spatial distribution of individual incomes relies on the Lorenz Curve and calculating the Gini coefficient. The Lorenz Curve $L(F)$ represents the national income fraction cumulatively earned by the cumulative population proportion $F \in [0, 1]$, ordered from lowest to highest income.

    The Gini coefficient measures the deviation level of the observed Lorenz Curve from the theoretical perfect equality line:
    
    $$\text{Gini} = 1 - 2 \int_{0}^{1} L(F) dF$$
    
    For international comparative analysis, the Theil inequality index is additionally calculated, which belongs to the generalized entropy measure family and has the property of being additively decomposable across groups and geographic subregions.

    ```text
      Cumulative Income
      Fraction L(F)
           ^
       1.0 |                              / Line of Perfect Equality
           |                             /  y = x
           |                            /
           |                           /   |   Inequality Area
           |                          /  A |
           |                         /     | 
           |                        /      v 
           |                       /  Lorenz Curve L(F)
           |                      /._ _ _ _ _ _ _ _ _ _
           |                     /
         0 +--------------------+----------------------->  Cumulative Population Fraction (F)
           0                                           1.0
    ```

    The World Bank centralizes these measurements through the Poverty and Inequality Platform (PIP) API, offering direct access to harmonized estimates based on nationally representative household surveys.

    ### Practical Development and Computational Instructions

    - Build a Python script interacting directly with the World Bank PIP API (https://api.worldbank.org/pip/v1), querying endpoints designed to extract the Lorenz curve and aggregated inequality statistics.
    - Download distribution data for three countries with dissimilar growth and welfare regimes for the most recent available survey year.
    - Code a numerical estimator in Python applying the trapezoidal rule (`numpy.trapz`) to accurately approximate the area under the empirical Lorenz curve and calculate the corresponding Gini coefficient.
    - Jointly plot the Lorenz Curves for selected countries against the perfect equality line, calculating the Theil index and income coefficient of variation in parallel.

    ### PIP API Endpoints

    | Endpoint | Request Type | Data Function in Platform | Key Input Parameters |
    | :--- | :--- | :--- | :--- |
    | `/pip/v1/lorenz-curve` | GET | Retrieves ordered Lorenz curve points | `country`, `year`, `povline` |
    | `/pip/v1/pip` | GET | Returns aggregated general poverty and inequality stats | `country`, `year`, `fill_gaps` |
    | `/pip/v1/grouped-stats` | GET | Queries pre-grouped data stats | `country`, `year` |
    | `/pip/v1/valid-years` | GET | Lists valid survey and interpolation years | `country` |
    """)
    return


if __name__ == "__main__":
    app.run()
