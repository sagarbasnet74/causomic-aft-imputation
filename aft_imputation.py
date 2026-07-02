"""
AFT-based imputation for left-censored proteomics data.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from typing import Optional, List


def _build_design_matrix(df, used_cols):
    """Build design matrix consistently for fit and predict."""
    if not used_cols:
        return np.ones((len(df), 1)), ["intercept"]
    
    dummies = pd.get_dummies(df[used_cols], drop_first=True)
    X = dummies.values
    X = np.column_stack([np.ones(X.shape[0]), X])
    x_names = ["intercept"] + list(dummies.columns)
    return X, x_names


def fit_aft_left_censored(
    df: pd.DataFrame,
    duration_col: str = "Intensity",
    event_col: str = "censored",
    covariate_cols: Optional[List[str]] = None,
    maxiter: int = 90,
) -> dict:
    if covariate_cols is None:
        covariate_cols = ["Run", "Feature"]

    y = df[duration_col].values
    event = df[event_col].values
    
    run_col = covariate_cols[0]
    feature_col = covariate_cols[1] if len(covariate_cols) > 1 else None
    
    n_total = len(df)
    n_observed = event.sum()
    n_runs = df[run_col].nunique()
    n_features = df[feature_col].nunique() if feature_col else 1
    
    # AGGRESSIVE model reduction
    full_model_params = 1 + (n_features - 1) + (n_runs - 1)
    reduced_model_params = 1 + (n_runs - 1)
    
    use_full_model = (feature_col is not None and 
                      n_observed >= 5 * full_model_params)
    
    use_reduced_model = (not use_full_model and 
                         n_observed >= 3 * reduced_model_params)
    
    if use_full_model:
        used_cols = covariate_cols
    elif use_reduced_model:
        used_cols = [run_col]
    else:
        used_cols = []
    
    X, x_names = _build_design_matrix(df, used_cols)
    
    def neg_loglik(params):
        beta = params[:-1]
        sigma = np.exp(params[-1])
        mu = X @ beta
        obs_mask = event == 1
        cens_mask = event == 0
        log_pdf = norm.logpdf(y[obs_mask], loc=mu[obs_mask], scale=sigma)
        log_cdf = norm.logcdf(y[cens_mask], loc=mu[cens_mask], scale=sigma)
        return -(np.sum(log_pdf) + np.sum(log_cdf))
    
    X_obs = X[event == 1]
    y_obs = y[event == 1]
    
    if len(y_obs) < X_obs.shape[1] + 2:
        return {
            "params": np.zeros(X.shape[1]),
            "scale": np.nanstd(y) if len(y) > 1 else 1.0,
            "loglik": np.nan,
            "success": False,
            "fallback": True,
            "used_cols": used_cols,
            "x_names": x_names,
        }

    beta_init = np.linalg.lstsq(X_obs, y_obs, rcond=None)[0]
    resid = y_obs - X_obs @ beta_init
    sigma_init = np.log(max(np.std(resid), 0.001))
    init_params = np.concatenate([beta_init, [sigma_init]])
    
    result = minimize(
        neg_loglik,
        init_params,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-6, "gtol": 1e-4},
    )
    
    return {
        "params": result.x[:-1],
        "scale": np.exp(result.x[-1]),
        "loglik": -result.fun,
        "success": result.success,
        "fallback": False,
        "used_cols": used_cols,
        "x_names": x_names,
    }


def predict_aft(
    df: pd.DataFrame,
    fit_result: dict,
    covariate_cols: Optional[List[str]] = None,
    censor_col: Optional[str] = None,
    censor_threshold_col: Optional[str] = None,
) -> np.ndarray:
    if fit_result.get("fallback", False):
        return np.full(len(df), np.nanmedian(df["Intensity"]))
    
    used_cols = fit_result.get("used_cols", covariate_cols[:1] if covariate_cols else ["Run"])
    X, _ = _build_design_matrix(df, used_cols)
    
    mu = X @ fit_result["params"]
    sigma = fit_result["scale"]
    predictions = mu.copy()
    
    if censor_col is not None and censor_threshold_col is not None:
        censored = df[censor_col].values == 0
        if censored.any():
            c = df.loc[censored, censor_threshold_col].values
            z = (c - mu[censored]) / sigma
            z = np.clip(z, -10, 10)
            phi_z = norm.pdf(z)
            Phi_z = norm.cdf(z)
            Phi_z = np.where(Phi_z < 1e-10, 1e-10, Phi_z)
            mills = phi_z / Phi_z
            predictions[censored] = mu[censored] - sigma * mills
    
    return predictions


def aft_impute(
    df: pd.DataFrame,
    intensity_col: str = "Intensity",
    run_col: str = "Run",
    feature_col: str = "Feature",
    censor_col: str = "censored",
    censor_threshold_col: str = "ABUNDANCE_cut",
    maxiter: int = 90,
) -> pd.DataFrame:
    result = df.copy()
    
    fit = fit_aft_left_censored(
        df,
        duration_col=intensity_col,
        event_col=censor_col,
        covariate_cols=[run_col, feature_col],
        maxiter=maxiter,
    )
    
    result["predicted"] = predict_aft(
        df,
        fit,
        covariate_cols=[run_col, feature_col],
        censor_col=censor_col,
        censor_threshold_col=censor_threshold_col,
    )
    
    censored = result[censor_col] == 0
    result.loc[censored, intensity_col] = result.loc[censored, "predicted"]
    
    return result