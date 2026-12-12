
import warnings
import pandas as pd
import numpy as np
import statsmodels.api as sm

from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import norm
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.adfvalues import mackinnonp
from scipy.special import expit

warnings.simplefilter(action = 'ignore', category = pd.errors.PerformanceWarning)
warnings.filterwarnings('ignore', category = RuntimeWarning)
warnings.filterwarnings('ignore', category = UserWarning)

# Segmentation summary
def segment_summary(
    bin_labels: pd.Series,
    y_true: pd.Series
) -> pd.DataFrame:
    
    """
    Summary table for segmentation.

    Description:
        Summary table for assigned segmentation.

    Args:
        bin_labels (pd.Series)  : Output from segmentation.
        y_true (pd.Series)      : The actual target.

    Returns:
        pd.DataFrame: The summary table for statistical tests.

    Notes:
        - N/A.
    """

    df = pd.DataFrame(
        {
            "segment": bin_labels,
            'default': y_true.values
        }
    )
    agg = {
        "n": ("default", "size"),
        "bad": ("default", "sum"),
        "odr": ("default", 'mean')
    }
    summary = (
        df.groupby("segment", observed = True)
        .agg(**agg)
        .reset_index()
        .sort_values("odr", ascending = False)
    )
    summary['good'] = summary['n'] - summary['bad']
    summary['cum_bad'] = summary['bad'].cumsum() / summary['bad'].sum()
    summary['cum_good'] = summary['good'].cumsum() / summary['good'].sum()
    summary['roc'] = (summary['cum_good'] - summary['cum_good'].shift(1, fill_value = 0)) * \
                    (summary['cum_bad'] + summary['cum_bad'].shift(1, fill_value = 0)) * 0.5
    summary['ks'] = abs(summary['cum_good'] - summary['cum_bad'])

    return summary

# Lifetime KS Test
def lifetime_ks(
    actual: dict,
    fitted: dict,
    cohort: dict
) -> dict:

    """
    KS-Test for the default timing of lifetime ODR.

    Description:
        The one sample K-S test tests the null hypothesis that a sample of data
        comes from a specified distribution. The sample is the defaulted accounts
        and the observation is the year (or month) in which each account defaults.
        The Gamma function is fitted as the distribution of the default timing,
        therefore the test compares two cumulative distribution functions of the
        default timing over the observed times t = 1, ..., m:
            1. Actual  : F_actual(t) = actual cumulative ODR(t) / actual cumulative ODR(m).
            2. Fitted  : F_fitted(t) = fitted cumulative ODR(t) / fitted cumulative ODR(m).
        D-statistic (KS-Stat) = max |F_actual(t) - F_fitted(t)|.
        The sample size n is the number of observed defaulted accounts in the pool
        (Chain-Ladder imputed values are excluded). The D-critical value at 5%
        significance is taken from the exact table for n <= 50 and 1.358 / sqrt(n)
        for n > 50. A D-statistic smaller than the D-critical value fails to reject
        the null hypothesis, and concludes that the default timing follows the
        fitted Gamma function. The test assesses the shape of the curve only, the
        level is aligned by the unbias calibration.

    Args:
        actual (dict)   : Weighted Chain-Ladder cumulative ODR by pool.
                          {pool (tuple): cumulative ODR (np.ndarray)}
        fitted (dict)   : Gamma fitted cumulative ODR by pool.
                          {pool (tuple): cumulative ODR (np.ndarray)}
        cohort (dict)   : Cohort table (Cumulative ODR) from cohort_builder() by pool.
                          The index level "n" is used to count the observed defaults.
                          {pool (tuple): cohort table (pd.DataFrame)}

    Returns:
        dict: {
            pool (tuple): {
                "n"          : int   — number of observed defaulted accounts,
                "KS-Stat"    : float — D-statistic,
                "D-Critical" : float — D-critical value at 5% significance,
                "Result"     : str   — "Pass" or "Fail"
            }
        }
    """

    d_critical = {
        1: 0.975,   2: 0.842, 3: 0.708,  4: 0.624,  5: 0.563,
        6: 0.519,   7: 0.483, 8: 0.454,  9: 0.43,   10: 0.409,
        11: 0.391, 12: 0.375, 13: 0.361, 14: 0.349, 15: 0.338,
        16: 0.327, 17: 0.318, 18: 0.309, 19: 0.301, 20: 0.294,
        21: 0.287, 22: 0.281, 23: 0.275, 24: 0.269, 25: 0.264,
        26: 0.259, 27: 0.254, 28: 0.25,  29: 0.246, 30: 0.242,
        31: 0.238, 32: 0.234, 33: 0.231, 34: 0.227, 35: 0.224,
        36: 0.221, 37: 0.218, 38: 0.215, 39: 0.213, 40: 0.21
    }

    print("=== Processing ===\n[KS Test for Gamma fitted curves]")

    ks_results = {}

    for i, pool in enumerate(actual.keys()):

        # Default timing distribution over the observed times
        actual_odr = np.asarray(actual[pool], dtype = float)
        m = len(actual_odr)
        fitted_odr = np.asarray(fitted[pool], dtype = float)[:m]
        actual_cdf = actual_odr / actual_odr[-1]
        fitted_cdf = fitted_odr / fitted_odr[-1]
        ks_stat = float(np.max(np.abs(actual_cdf - fitted_cdf)))

        # Number of observed defaulted accounts (Imputed values excluded)
        table = cohort[pool]
        last_cum = table.ffill(axis = 1).iloc[:, -1].to_numpy()
        n_account = table.index.get_level_values("n").to_numpy()
        n = int(round(np.nansum(last_cum * n_account)))

        # Get D-Critical value for the test
        if n > 40 and n <= 45:
            d_crit = 0.198
        elif n > 45 and n <= 50:
            d_crit = 0.188
        elif n > 50:
            d_crit = 1.358 / np.sqrt(n) #Asymptotic critical value at 5% significance
        else:
            d_crit = d_critical[n]

        # KS Test Result
        if ks_stat < d_crit:
            ks_result = "Pass"
        else:
            ks_result = "Fail"

        ks_results[pool] = {
            "n": n,
            "KS-Stat": ks_stat,
            "D-Critical": float(d_crit),
            "Result": ks_result
        }
        print(f"    [✓] Pool {i}: Segment - {pool}")

    return ks_results

# VIF Test for multicollinearity of independence variables
def vif_test(
    x: np.ndarray
) -> list:

    """
    Variance Inflation Factor (VIF) for multicollinearity.

    Description:
        In modelling development, multicollinearity is a phenomenon in which two or more predictor variables
        in a multiple regression model are highly correlated, meaning that one can be linearly predicted
        from the others with a substantial degree of accuracy.
        
        The Variance Inflation Factor (VIF) computation is used to depict the existence of multicollinearity
        (correlation between independence variables) in a regression analysis. The VIF quantifies how much
        the variance of the estimated regression coefficients are inflated as compared to when the predictor
        variables are not linearly related.

    Args:
        x (np.ndarray): Input data of independence variables MEV(s) in the model.

    Returns:
        List: List of VIF on each independence variables MEV(s) in the model.

    Notes:
        - If the VIF is less than (<) 5, the model is passed multicollinearity assumption.
        - If the VIF is greater than or equal to (>=) 5, the model is not passed multicollinearity assumption.
    """

    # VIF is equal to 1 if only 1 variable in the combination
    if x.shape[1] == 1:
        vif = [0, 1]
    else:
        vif = [variance_inflation_factor(x, i) for i in range(x.shape[1])]
        vif[0] = 0 #Intercept do not need to calculate VIF

    return vif

# Anderson-Darling Test for residual normality
def and_dar_test(
    residual: pd.Series
) -> float:
    
    """
    Anderson-Darling Test for residual normality.

    Description:
        The Anderson-Darling test tests the null hypothesis that a sample is 
        drawn from a population that follows a particular distribution, which is
        a normal distribution in this case. The mean and variance are estimated
        from the sample. The p-value is returned directly from statsmodels normal_ad().

    Args:
        residual (pd.Series): Model residual from statsmodels.

    Returns:
        Float: p-value.

    Notes:
        - If the p-value is greater than (>) 0.05, the residual is followed normal distribution.
        - If the p-value is less than or equal to (<=) 0.05, the model is not passed normality assumption.
    """
    
    _, p_value = normal_ad(np.asarray(residual))

    return p_value

# Engle-Granger Test for residual stationary (Co-integrated)
def coint_test(
    residual: pd.Series,
    n_vars: int
) -> float:

    """
    Engle-Granger Cointegration Test for residual stationary.

    Description:
        The time series model is generally required stationary variables in the model.
        However, it might limit the comprehensive combination if selecting only stationary variables.

        The Engle-Granger Cointegration methodology is leveraged two-stages regression as following.
        First, assuming all independence variables are unit-root (non-stationary).
        Second, using the linear combination of independence variables run regression (With intercept).
        Third, ADF testing on model residuals (No constant and no trend) instead of each independence variables.
        If the residuals are stationary, the independence variables are cointegrated.

        The residuals come from an OLS fit that minimises their variance, so the standard
        Dickey-Fuller critical values overstate stationarity. The p-value is taken from the
        MacKinnon (2010) response surface for cointegration with N = n_vars + 1 variables,
        which is equivalent to statsmodels coint(y, X, trend = "c").

    Args:
        residual (pd.Series) : Model residual from statsmodels (OLS with intercept).
        n_vars (int)         : Number of independent variables in the model (Excluding intercept).

    Returns:
        float: p-value.

    Notes:
        - If the p-value is less than or equal to (<=) 0.1, the residual is stationary.
        - If the p-value is greater than (>) 0.1, the model is not passed stationary assumption.
        - The limitation of Engle-Granger Cointegration methodology:
            - The cointegration result is appropriate for two variables. For multiple variables, the Johansen cointegration test is better.
            - The method assumes a linear cointegrating relationship, which may not hold in all cases.
            - The results can be sensitive to the choice of the dependent variable in the cointegrating regression.
    """

    adf_stat = adfuller(
        residual,
        maxlag = None,
        regression = "n", #No constant and No trend.
        autolag = "AIC"
    )[0]
    p_value = mackinnonp(
        adf_stat,
        regression = "c", #Intercept in the cointegrating regression.
        N = n_vars + 1
    )

    return float(p_value)

# Back-testing
def back_testing(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model: callable,
    model_method: str,
    mean_cf: float = None,
    std_cf: float = None
) -> float:
    
    """
    In-sample back-testing.

    Description:
        The In-sample back-testing or exceed rate evaluates model performance on observations
        that are used to develop the model by comparing values predicted by the model to
        historical values. By calculating prediction intervals at 95% confidence level,
        analysing discrepancies between the actual and prediction. Higher incidence of
        discrepancies does not necessarily mean the model should be rejected.

    Args:
        X_train (pd.DataFrame)          : The transformed MEV(s) Data.
        y_train (pd.Series)             : The dependence variable target data (Logit, CF or CCI).
        model (callable)                : The tranined regression model.
        model_method (str)              : Name of the regression method. The function is computed;
                                        1) model_method = "Logit" --> %ODR vs %predicted ODR.
                                        2) model_method = "CF" --> Inverse CF and compute %ODR vs %predicted ODR.
                                        3) model_method = "CCI" --> CCI vs predicted CCI.
        mean_cf (float, optional)       : Mean of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        std_cf (float, optional)        : Standard deviation of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.

    Returns:
        Float: Exceed rate.

    Notes:
        - N/A.
    """

    if model_method == "CCI":
        y_pred = model.predict(X_train)
        y_true = y_train.copy()

    if model_method == "Logit":
        y_pred = expit(model.predict(X_train))
        y_true = expit(y_train)

    if model_method == "CF":
        y_pred = pd.Series(norm.cdf((model.predict(X_train)) * std_cf + mean_cf))
        y_true = pd.Series(norm.cdf(y_train * std_cf + mean_cf))

    sd = y_pred.std()
    upper = y_pred + 2 * sd
    lower = y_pred - 2 * sd
    exceed_rate = (y_true.lt(lower).sum() + y_true.gt(upper).sum()) / len(y_true)
    
    return exceed_rate

# Out-sample testing
def out_sample_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_method: str,
    mean_cf: float = None,
    std_cf: float = None,
    test_size: int = 12
) -> float:

    """
    Out-sample back-testing.

    Description:
        For the out-of-sample testing or breach rate, a rolling windows approach was leveraged.
        The rolling window segregates the data into training sample and testing sample, with the observations
        are in the rolling window used as the training sample. The model with the selected variables is then
        re-fitting on the training sample and its performance is evaluated on the testing sample by calculating
        prediction intervals at 95% and analysing discrepancies.

        The training window is fixed at half of the data and rolls forward by 1 month.
        Each round tests the next test_size months. For example, 60 months with test_size = 12:
            Round 1  --> train 1-30,  test 31-42
            Round 2  --> train 2-31,  test 32-43
            ...
            Round 19 --> train 19-48, test 49-60

    Args:
        X_train (pd.DataFrame)          : The transformed MEV(s) Data.
        y_train (pd.Series)             : The dependence variable target data (Logit, CF or CCI).
        model_method (str)              : Name of the regression method. The function is computed;
                                        1) model_method = "Logit" --> %ODR vs %predicted ODR.
                                        2) model_method = "CF" --> Inverse CF and compute %ODR vs %predicted ODR.
                                        3) model_method = "CCI" --> CCI vs predicted CCI.
        mean_cf (float, optional)       : Mean of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        std_cf (float, optional)        : Standard deviation of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        test_size (int)                 : Number of months tested in each round. Default is 12.

    Returns:
        Float: Breach rate.

    Notes:
        - Every round has the same test length, so the late months are not over-weighted.
    """

    size = len(X_train)
    train_size = size // 2 #Fixed training window (half of the data)

    breach = []
    tested = []
    for i in range(train_size, size - test_size + 1): #Roll by 1 month until the last full test window
        X_train_sample, X_test_sample = X_train.iloc[i - train_size:i], X_train.iloc[i:i + test_size]
        y_train_sample, y_test_sample = y_train.iloc[i - train_size:i], y_train.iloc[i:i + test_size]

        #Re-fitting model with the same combination but different periods
        model = sm.OLS(y_train_sample, X_train_sample).fit() #Do not need to constant --> already had in data

        if model_method == "CCI":
            y_pred = model.predict(X_test_sample)
            y_true = y_test_sample.copy()

        if model_method == "Logit":
            y_pred = expit(model.predict(X_test_sample))
            y_true = expit(y_test_sample)

        if model_method == "CF":
            y_pred = pd.Series(norm.cdf((model.predict(X_test_sample)) * std_cf + mean_cf))
            y_true = pd.Series(norm.cdf(y_test_sample * std_cf + mean_cf))

        sd = y_pred.std()
        upper = y_pred + 2 * sd
        lower = y_pred - 2 * sd
        breach.append(y_true.lt(lower).sum() + y_true.gt(upper).sum())
        tested.append(len(y_true))
    breach_total = sum(breach)

    return breach_total / sum(tested) #Divided by number of tested observations
