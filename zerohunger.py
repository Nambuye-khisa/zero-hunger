# SDG 2 — Zero Hunger: Project Report (1-page) + Implementation Notebook

# SDG2_zero_hunger_notebook.py
# Jupyter-style script. Run cells sequentially in a notebook or execute as a script.

# 1. Imports
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt

# 2. Configuration
DATA_PATH = 'C://Users//ck01917//Downloads//archive (3)\yield_df.csv' 
TARGET_COL = 'hg/ha_yield'  # target column name
RANDOM_STATE = 42
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

# 3. Load data
df = pd.read_csv(DATA_PATH)
print('Loaded dataset with', df.shape[0], 'rows and', df.shape[1], 'columns')

# Quick glance
print(df.head())
print(df.describe(include='all'))

# 4. Basic cleaning
# Drop rows where target is missing
df = df.dropna(subset=[TARGET_COL])

# Example: fill numeric missing with median, categorical with mode
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL in numeric_cols:
    numeric_cols.remove(TARGET_COL)
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

for c in numeric_cols:
    if df[c].isna().sum() > 0:
        df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isna().sum() > 0:
        df[c] = df[c].fillna(df[c].mode()[0])

# 5. Feature engineering examples
# If 'sowing_date' exists convert to day of year
if 'sowing_date' in df.columns:
    df['sowing_date'] = pd.to_datetime(df['sowing_date'], errors='coerce')
    df['sowing_doy'] = df['sowing_date'].dt.dayofyear
    if 'sowing_date' in cat_cols:
        cat_cols.remove('sowing_date')
    if 'sowing_doy' not in numeric_cols:
        numeric_cols.append('sowing_doy')

# Example: create growing degree days if temps available
if set(['temp_mean']).issubset(df.columns):
    # simplistic GDD: sum of (temp_mean - base_temp) clipped at 0 over season is better; here just use mean as placeholder
    df['gdd_proxy'] = df['temp_mean'] - 10  # base temp 10C example
    numeric_cols.append('gdd_proxy')

# 6. Train/test split
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print('Train size:', X_train.shape, 'Test size:', X_test.shape)

# 7. Preprocessing pipeline
# For categorical columns, use OneHotEncoder (handle_unknown='ignore')
# For numeric columns, scale features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ],
    remainder='drop'
)

# 8. Baseline model (Linear Regression)
baseline_pipe = Pipeline(steps=[('pre', preprocessor), ('model', LinearRegression())])
baseline_pipe.fit(X_train, y_train)

y_pred_base = baseline_pipe.predict(X_test)
print('Baseline LR MAE:', mean_absolute_error(y_test, y_pred_base))
print('Baseline LR RMSE:', np.sqrt(mean_squared_error(y_test, y_pred_base)))
print('Baseline LR R2:', r2_score(y_test, y_pred_base))

# 9. Random Forest with simple hyperparameter tuning
rf_pipe = Pipeline(steps=[('pre', preprocessor), ('model', RandomForestRegressor(random_state=RANDOM_STATE))])
param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [None, 10, 20],
    'model__min_samples_split': [2, 5]
}

search = GridSearchCV(rf_pipe, param_grid, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1, verbose=1)
search.fit(X_train, y_train)
print('Best params:', search.best_params_)

best_rf = search.best_estimator_
y_pred = best_rf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print('Random Forest MAE:', mae)
print('Random Forest RMSE:', rmse)
print('Random Forest R2:', r2)

# 10. Feature importance (approximate) — for tree-based model
# Need to extract feature names after preprocessing
preproc = best_rf.named_steps['pre']
# numeric names stay as numeric_cols
num_features = numeric_cols
# get categorical feature names from onehot encoder
cat_feature_names = []
if len(cat_cols) > 0:
    ohe = preproc.named_transformers_['cat']
    try:
        ohe_features = ohe.get_feature_names_out(cat_cols)
    except Exception:
        # older sklearn
        ohe_features = ohe.get_feature_names(cat_cols)
    cat_feature_names = list(ohe_features)
all_features = list(num_features) + cat_feature_names

importances = best_rf.named_steps['model'].feature_importances_
feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)
print('Top features:\n', feat_imp.head(10))

# 11. Save model
model_path = os.path.join(MODEL_DIR, 'rf_yield.joblib')
joblib.dump(best_rf, model_path)
print('Saved model to', model_path)

# 12. Quick plots
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel('Observed yield')
plt.ylabel('Predicted yield')
plt.title('Observed vs Predicted Yield')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
plt.show()

plt.figure()
feat_imp.head(15).plot(kind='bar')
plt.title('Top 15 Feature Importances')
plt.tight_layout()
plt.show()
