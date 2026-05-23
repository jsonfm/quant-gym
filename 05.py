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
    # Exercise 5: Non-Linear Yield Curve Modeling using Autoencoders vs. PCA
    
    ### Theoretical Foundations and Market Implications
    
    The term structure of interest rates represents the empirical relationship between the yield of debt instruments of equal credit quality and their respective maturities. Traditional analysis reduces the dimensionality of this curve via Principal Component Analysis (PCA), mapping returns to three classic linear factors that capture most market behavior:
    
    - **Level Factor (PC1)**: Expresses a homogeneous and parallel shift of the yield curve across all maturities.
    - **Slope Factor (PC2)**: Captures relative changes between short and long-term interest rates, sensitive to monetary policy decisions.
    - **Curvature Factor (PC3)**: Describes the behavior of the curve's mid-section (medium-term rates) versus the extremes, commonly approximated via butterfly spread structures.
    
    Autoencoders introduce a non-linear encoding alternative using deep neural networks that compress and reconstruct the original curve more flexibly. Their structure allows modeling non-linear distortions and complex non-Gaussian behaviors, facilitating the development of sophisticated models like the Nelson-Siegel autoencoder family, which are widely used to design arbitrage strategies and detect anomalies or relative pricing misalignments in sovereign bond markets.
    
    ```text
        --->   [ Encoding Layer ]   --->   (Dimension = 3)
             (Maturities)                                                    (Level, Slope, Curvature)
                  |                                                                       |
                  v                                                                       v
       <---  <------------------+
    ```
    
    ### Practical Development and Computational Instructions
    
    - Download US Treasury bond interest rate series (3M to 30Y maturities) for a ten-year horizon using the FRED database API.
    - Program classic linear PCA analysis on daily interest rate differences, calculating the cumulative proportion of variance explained by the first three components.
    - Design an autoencoder architecture in PyTorch with three linear nodes in the hidden layer or bottleneck to force latent space compression to analogous level, slope, and curvature factors.
    - Train the autoencoder optimizing weights via the Adam optimizer and mean squared error (MSE) loss function.
    - Evaluate comparative out-of-sample reconstruction MSE performance between the linear PCA model and the non-linear autoencoder.
    """)
    return


if __name__ == "__main__":
    app.run()
