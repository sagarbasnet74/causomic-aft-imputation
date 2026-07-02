"""
Streamlit App: AFT Imputation vs Linear Regression for Proteomics MNAR Data

Interactive proof-of-work demonstrating the statistical superiority of
AFT (Accelerated Failure Time) imputation over linear regression for
left-censored proteomics data.
"""

import sys
sys.path.insert(0, 'src')

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from causomic.data_analysis.aft_imputation import fit_aft_left_censored, predict_aft


st.set_page_config(page_title="AFT Imputation Demo", layout="wide")

st.title("AFT Imputation for Causomic")
st.markdown("""
**Independent extension of [Vitek-Lab/Causomic](https://github.com/Vitek-Lab/Causomic)**

This demo compares **AFT (Accelerated Failure Time)** imputation vs **Linear Regression**
imputation for missing-not-at-random (MNAR) proteomics data with left-censoring.
""")


def generate_data(n_proteins, n_runs, n_features, true_sigma, censoring_rate, seed):
    """Generate synthetic proteomics data with true left-censoring."""
    np.random.seed(seed)
    data = []
    
    for protein_idx in range(n_proteins):
        protein_name = f"P{protein_idx+1}"
        true_intercept = np.random.uniform(8, 12)
        true_run_effects = np.random.normal(0, 0.5, n_runs)
        true_feature_effects = np.random.normal(0, 1.0, n_features)
        detection_limit = np.random.uniform(5.5, 7.0)
        
        for run_idx in range(n_runs):
            for feat_idx in range(n_features):
                true_intensity = (
                    true_intercept 
                    + true_run_effects[run_idx] 
                    + true_feature_effects[feat_idx]
                    + np.random.normal(0, true_sigma)
                )
                
                is_censored = true_intensity < detection_limit
                observed = true_intensity if not is_censored else detection_limit
                
                data.append({
                    'Protein': protein_name,
                    'Run': f'R{run_idx}',
                    'Feature': f'F{feat_idx}',
                    'true_intensity': true_intensity,
                    'observed': observed,
                    'censored': 1 if not is_censored else 0,
                    'detection_limit': detection_limit,
                })
    
    return pd.DataFrame(data)


def linear_impute(df):
    """Linear regression imputation (current Causomic method)."""
    df = df.copy()
    run_dummies = pd.get_dummies(df['Run'], prefix='Run')
    feature_dummies = pd.get_dummies(df['Feature'], prefix='Feature')
    X = pd.concat([run_dummies, feature_dummies], axis=1)
    
    observed_mask = df['censored'] == 1
    X_obs = X[observed_mask]
    y_obs = df.loc[observed_mask, 'observed']
    
    if len(y_obs) == 0 or X_obs.shape[1] >= len(y_obs):
        df['linear_imputed'] = df['observed']
        return df
    
    model = LinearRegression()
    model.fit(X_obs, y_obs)
    
    censored_mask = df['censored'] == 0
    X_cens = X[censored_mask]
    df.loc[censored_mask, 'linear_imputed'] = model.predict(X_cens)
    df.loc[observed_mask, 'linear_imputed'] = df.loc[observed_mask, 'observed']
    
    return df


def aft_impute_demo(df):
    """AFT imputation (new method)."""
    df = df.copy()
    fit = fit_aft_left_censored(
        df, duration_col='observed', event_col='censored',
        covariate_cols=['Run', 'Feature'], maxiter=90
    )
    
    if fit['success'] and not fit.get('fallback', False):
        df['aft_imputed'] = predict_aft(
            df, fit, censor_col='censored', censor_threshold_col='detection_limit'
        )
    else:
        df['aft_imputed'] = df['observed']
    
    return df


# Sidebar controls
st.sidebar.header("Simulation Parameters")
n_proteins = st.sidebar.slider("Proteins", 3, 10, 5)
n_runs = st.sidebar.slider("Runs (replicates)", 5, 20, 10)
n_features = st.sidebar.slider("Features per protein", 3, 10, 5)
true_sigma = st.sidebar.slider("Noise level (sigma)", 0.5, 3.0, 1.5, 0.1)
censoring_rate = st.sidebar.slider("Target censoring rate", 0.05, 0.50, 0.30, 0.05)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)

# Adjust detection limit to hit target censoring rate
# (approximate: lower limit = more censoring)
detection_limit_offset = st.sidebar.slider(
    "Detection limit offset", -2.0, 2.0, 0.0, 0.1,
    help="Lower = more censoring, Higher = less censoring"
)

if st.sidebar.button("Generate & Compare"):
    with st.spinner("Generating data and running imputation..."):
        df = generate_data(n_proteins, n_runs, n_features, true_sigma, censoring_rate, seed)
        
        # Adjust detection limit to hit target rate
        current_rate = (df['censored'] == 0).mean()
        if current_rate < censoring_rate:
            df['detection_limit'] += detection_limit_offset
            df['censored'] = (df['true_intensity'] < df['detection_limit']).astype(int)
            df.loc[df['censored'] == 0, 'observed'] = df.loc[df['censored'] == 0, 'detection_limit']
            df.loc[df['censored'] == 1, 'observed'] = df.loc[df['censored'] == 1, 'true_intensity']
        
        df = linear_impute(df)
        df = aft_impute_demo(df)
        
        # Metrics
        censored = df[df['censored'] == 0]
        
        if len(censored) > 0:
            true_vals = censored['true_intensity'].values
            
            lin_vals = censored['linear_imputed'].values
            lin_bias = np.mean(lin_vals - true_vals)
            lin_rmse = np.sqrt(np.mean((lin_vals - true_vals)**2))
            
            aft_vals = censored['aft_imputed'].values
            aft_bias = np.mean(aft_vals - true_vals)
            aft_rmse = np.sqrt(np.mean((aft_vals - true_vals)**2))
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Censored Values", len(censored))
            col2.metric("Linear Bias", f"{lin_bias:+.3f}", f"{aft_bias - lin_bias:+.3f}")
            col3.metric("AFT Bias", f"{aft_bias:+.3f}")
            
            col1, col2 = st.columns(2)
            col1.metric("Linear RMSE", f"{lin_rmse:.3f}")
            col2.metric("AFT RMSE", f"{aft_rmse:.3f}", f"{lin_rmse - aft_rmse:.3f}")
            
            # Bar chart comparison
            st.subheader("Performance Comparison")
            metrics_df = pd.DataFrame({
                'Metric': ['Bias', 'RMSE'],
                'Linear Regression': [abs(lin_bias), lin_rmse],
                'AFT Imputation': [abs(aft_bias), aft_rmse]
            })
            
            fig, ax = plt.subplots(figsize=(10, 5))
            x = np.arange(len(metrics_df))
            width = 0.35
            ax.bar(x - width/2, metrics_df['Linear Regression'], width, label='Linear Regression', color='coral')
            ax.bar(x + width/2, metrics_df['AFT Imputation'], width, label='AFT Imputation', color='seagreen')
            ax.set_ylabel('Value')
            ax.set_title('AFT vs Linear Regression (Lower is Better)')
            ax.set_xticks(x)
            ax.set_xticklabels(metrics_df['Metric'])
            ax.legend()
            st.pyplot(fig)
            
            # Scatter plot: True vs Imputed
            st.subheader("True vs Imputed Values (Censored Only)")
            fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            ax1.scatter(true_vals, lin_vals, alpha=0.6, color='coral')
            ax1.plot([true_vals.min(), true_vals.max()], [true_vals.min(), true_vals.max()], 'k--', label='Perfect')
            ax1.set_xlabel('True Intensity')
            ax1.set_ylabel('Linear Imputed')
            ax1.set_title(f'Linear Regression (RMSE: {lin_rmse:.3f})')
            ax1.legend()
            
            ax2.scatter(true_vals, aft_vals, alpha=0.6, color='seagreen')
            ax2.plot([true_vals.min(), true_vals.max()], [true_vals.min(), true_vals.max()], 'k--', label='Perfect')
            ax2.set_xlabel('True Intensity')
            ax2.set_ylabel('AFT Imputed')
            ax2.set_title(f'AFT Imputation (RMSE: {aft_rmse:.3f})')
            ax2.legend()
            
            st.pyplot(fig2)
            
            # Data table
            st.subheader("Per-Protein Breakdown")
            protein_metrics = []
            for protein in df['Protein'].unique():
                p_cens = censored[censored['Protein'] == protein]
                if len(p_cens) > 0:
                    p_true = p_cens['true_intensity'].values
                    p_lin = p_cens['linear_imputed'].values
                    p_aft = p_cens['aft_imputed'].values
                    protein_metrics.append({
                        'Protein': protein,
                        'N_Censored': len(p_cens),
                        'Linear_Bias': np.mean(p_lin - p_true),
                        'AFT_Bias': np.mean(p_aft - p_true),
                        'Linear_RMSE': np.sqrt(np.mean((p_lin - p_true)**2)),
                        'AFT_RMSE': np.sqrt(np.mean((p_aft - p_true)**2)),
                    })
            
            st.dataframe(pd.DataFrame(protein_metrics).style.highlight_min(
                subset=['AFT_Bias', 'AFT_RMSE'], color='lightgreen'
            ))
            
            # Sample data
            st.subheader("Sample Censored Observations")
            sample = censored[['Protein', 'Run', 'Feature', 'true_intensity', 
                              'detection_limit', 'linear_imputed', 'aft_imputed']].head(10)
            st.dataframe(sample.style.format({
                'true_intensity': '{:.3f}',
                'detection_limit': '{:.3f}',
                'linear_imputed': '{:.3f}',
                'aft_imputed': '{:.3f}'
            }))
        else:
            st.warning("No censored values generated. Increase censoring rate or adjust detection limit.")

st.sidebar.markdown("---")
st.sidebar.info("""
**About**: This app demonstrates AFT imputation for left-censored
proteomics data, matching the methodology used in R/MSstats.
""")