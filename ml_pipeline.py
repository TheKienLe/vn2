import pandas as pd
import numpy as np
import lightgbm as lgb
import warnings
from datetime import datetime

# --- Core mlforecast Imports ---
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

warnings.filterwarnings("ignore")

# ==============================================================================
# Part 0: Data Simulation & Preparation
# ==============================================================================
# In your project, load your real, merged DataFrame here.
np.random.seed(42)
num_skus = 599
# Ensure data goes back far enough for the first backtest fold (start of 2023)
start_date = '2022-01-01'
end_date = '2024-04-08'
dates = pd.to_datetime(pd.date_range(start_date, end_date, freq='W-MON'))
num_weeks = len(dates)

all_sku_pairs = []
for s in range(30):
    for p in range(num_skus // 30 + 1):
        if len(all_sku_pairs) < num_skus:
            all_sku_pairs.append((s, p))

data_list = []
for store, product in all_sku_pairs:
    base_sales = np.random.randint(0, 30)
    seasonality = 10 * (np.sin(np.arange(num_weeks) * 2 * np.pi / 52) + 1)
    noise = np.random.gamma(2, 2, num_weeks)
    sales = np.maximum(0, base_sales + seasonality + noise)
    for i in range(num_weeks):
        data_list.append({'Store': store, 'Product': product, 'Date': dates[i], 'Sales': sales[i]})
full_df = pd.DataFrame(data_list)

master_data_list = []
for store, product in all_sku_pairs:
    master_data_list.append({
        'Store': store, 'Product': product,
        'ProductGroup': f'PG_{product % 10}', 'Division': f'Div_{product % 3}',
        'Department': f'D_{product % 5}', 'DepartmentGroup': f'DG_{product % 2}',
        'StoreFormat': f'SF_{store % 3}', 'Format': f'F_{store % 3}' # Duplicated
    })
master_df = pd.DataFrame(master_data_list)
df = pd.merge(full_df, master_df, on=['Store', 'Product'])
df['unique_id'] = df['Store'].astype(str) + '_' + df['Product'].astype(str)
df = df.rename(columns={'Date': 'ds', 'Sales': 'y'})
# --- (End of Data Simulation) ---


# ==============================================================================
# Part 1: Grey-Zone Feature Engineering Functions
# ==============================================================================

def create_abc_xyz_features(df):
    """Creates ABC/XYZ static features based on sales value and volatility."""
    summary = df.groupby('unique_id')['y'].agg(['sum', 'mean', 'std']).reset_index()
    summary['std'] = summary['std'].fillna(0)
    
    # Calculate CV
    summary['cv'] = np.where(summary['mean'] > 0, summary['std'] / summary['mean'], 0)
    
    # Sort by sales value for ABC
    summary = summary.sort_values(by='sum', ascending=False)
    summary['cumulative_sum'] = summary['sum'].cumsum()
    summary['cumulative_perc'] = summary['cumulative_sum'] / summary['sum'].sum()
    
    # ABC Classification
    summary['abc_category'] = np.where(summary['cumulative_perc'] <= 0.8, 'A',
                               np.where(summary['cumulative_perc'] <= 0.95, 'B', 'C'))
    
    # XYZ Classification
    summary['xyz_category'] = np.where(summary['cv'] <= 0.5, 'X',
                               np.where(summary['cv'] <= 1.0, 'Y', 'Z'))
    
    summary['abc_xyz_category'] = summary['abc_category'] + summary['xyz_category']
    
    return summary[['unique_id', 'abc_xyz_category']]

def create_holiday_features(df):
    """Creates binary holiday features for key retail periods."""
    df['week_of_year'] = df['ds'].dt.isocalendar().week
    # Example holidays: Spring peak (around Easter), pre-Christmas, Christmas
    df['is_spring_peak'] = df['week_of_year'].isin([14, 15]).astype(int)
    df['is_pre_christmas_rush'] = df['week_of_year'].isin([47, 48]).astype(int)
    df['is_christmas_week'] = df['week_of_year'].isin([51, 52]).astype(int)
    return df


# ==============================================================================
# Part 2: Configuration & Backtesting Setup
# ==============================================================================
ALPHA = 0.833 # For Pinball Loss and Quantile Regression

# Your custom backtesting folds
BACKTESTING_FOLDS = [
    {'start_week': '2024/8', 'end_week': '2024/15', 'weight': 0.35},
    {'start_week': '2023/52', 'end_week': '2024/7', 'weight': 0.25},
    {'start_week': '2023/44', 'end_week': '2023/51', 'weight': 0.10},
    {'start_week': '2023/36', 'end_week': '2023/43', 'weight': 0.10},
    {'start_week': '2023/16', 'end_week': '2023/23', 'weight': 0.20},
]

# Function to parse your week format
def week_to_date(week_str):
    return datetime.strptime(f'{week_str}-1', "%Y/%W-%w").date()

# ==============================================================================
# Part 3: Evaluation Metric Functions
# ==============================================================================

def pinball_loss(y_true, y_pred, alpha=ALPHA):
    error = y_true - y_pred
    return np.mean(np.maximum(alpha * error, (alpha - 1) * error))

def coverage_rate(y_true, y_pred):
    return np.mean(y_true <= y_pred)

def bias(y_true, y_pred):
    return np.mean(y_pred - y_true)

# ==============================================================================
# Part 4: The Core Experiment Pipeline
# ==============================================================================

def run_experiment(df, static_features, lags, lag_transforms, date_features):
    """
    Runs a full backtesting experiment for a given feature configuration.
    """
    lgbm_model = lgb.LGBMRegressor(objective='quantile', alpha=ALPHA, random_state=42, n_jobs=-1)
    
    mf = MLForecast(
        models={'LGBM': lgbm_model},
        freq='W-MON',
        lags=lags,
        lag_transforms=lag_transforms,
        date_features=date_features,
    )
    
    results = []
    for fold in BACKTESTING_FOLDS:
        val_start = pd.to_datetime(week_to_date(fold['start_week']))
        val_end = pd.to_datetime(week_to_date(fold['end_week']))
        train_end = val_start - pd.Timedelta(days=1)
        horizon = (val_end - val_start).days // 7 + 1
        
        train_df = df[df['ds'] <= train_end]
        val_df = df[(df['ds'] >= val_start) & (df['ds'] <= val_end)]
        
        mf.fit(train_df, static_features=static_features)
        predictions = mf.predict(h=horizon)
        
        eval_df = pd.merge(val_df, predictions, on=['unique_id', 'ds'])
        
        loss = pinball_loss(eval_df['y'], eval_df['LGBM'])
        coverage = coverage_rate(eval_df['y'], eval_df['LGBM'])
        b = bias(eval_df['y'], eval_df['LGBM'])
        
        results.append({
            'fold': f"{fold['start_week']}-{fold['end_week']}",
            'weight': fold['weight'],
            'pinball_loss': loss,
            'coverage_rate': coverage,
            'bias': b
        })
        
    results_df = pd.DataFrame(results)
    weighted_pinball = (results_df['pinball_loss'] * results_df['weight']).sum()
    
    print(results_df.round(3))
    print(f"\nWeighted Average Pinball Loss: {weighted_pinball:.4f}\n")
    
    return weighted_pinball, results_df


# ==============================================================================
# Part 5: Execution of Experiments
# ==============================================================================

# --- Prepare data with all potential features ---
df_features = df.drop(columns=['Format']) # Remove duplicated column
df_features = create_holiday_features(df_features)
abc_xyz_df = create_abc_xyz_features(df_features)
df_features = pd.merge(df_features, abc_xyz_df, on='unique_id')

# Convert all static features to category for efficiency
static_cols_all = [
    'Store', 'Product', 'ProductGroup', 'Division', 'Department', 
    'DepartmentGroup', 'StoreFormat', 'abc_xyz_category'
]
for col in static_cols_all:
    if col in df_features.columns:
        df_features[col] = df_features[col].astype('category')

# --- Experiment 1: Crucial Features Only ---
print("="*30)
print("  Running Experiment 1: Crucial Features Only")
print("="*30)

config_crucial = {
    "static_features": [c for c in static_cols_all if c != 'abc_xyz_category'],
    "lags": [1, 2, 52],
    "lag_transforms": {
        1: [RollingMean(window_size=4), RollingStd(window_size=4)]
    },
    "date_features": [] # No extra date features for the crucial set
}
score_crucial, _ = run_experiment(df_features, **config_crucial)


# --- Experiment 2: Crucial + Grey Zone Features ---
print("="*30)
print("  Running Experiment 2: Crucial + Grey Zone Features")
print("="*30)

config_full = {
    "static_features": static_cols_all, # Include ABC/XYZ
    "lags": [1, 2, 3, 4, 26, 52], # Add grey zone lags
    "lag_transforms": {
        1: [
            RollingMean(window_size=4), RollingStd(window_size=4),
            RollingMean(window_size=8), RollingStd(window_size=8) # Add grey zone rolls
        ]
    },
    "date_features": ['week_of_year'] # Use the holiday-generated feature
}
score_full, _ = run_experiment(df_features, **config_full)

# --- Conclusion ---
print("="*30)
print("              Feature Selection Conclusion")
print("="*30)
print(f"Crucial Features Only - Weighted Pinball Loss: {score_crucial:.4f}")
print(f"Crucial + Grey Zone - Weighted Pinball Loss: {score_full:.4f}")

if score_full < score_crucial:
    print("\nRecommendation: The FULL feature set (Crucial + Grey Zone) performed better.")
    print("Proceed with the richer feature set for your final model.")
else:
    print("\nRecommendation: The CRUCIAL feature set performed better or equally well.")
    print("The simpler model is preferred. Proceed with the crucial features only.")