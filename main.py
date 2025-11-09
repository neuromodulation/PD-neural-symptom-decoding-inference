import os
import pandas as pd
import catboost
import skops.io as sio
from matplotlib import pyplot as plt

MODEL_PATH_CatBoost = "models/CB_regression_bk_ecog_stn.cbm"
MODEL_PATH_LinearModel = "models/LM_regression_dk_ecog_stn.skops"

model_cb = catboost.CatBoostRegressor()
model_cb.load_model(MODEL_PATH_CatBoost)
model_lm = sio.load(MODEL_PATH_LinearModel)

PATH_Features = "/Users/Timon/Library/CloudStorage/OneDrive-Charité-UniversitätsmedizinBerlin/Shared Documents - ICN Data World/General/Data/UCSF_OLARU/features/merged_std_10s_window_length/all_merged_preprocessed_with_condition_pkgnormed.csv"
df_features = pd.read_csv(PATH_Features, index_col=0)
df_features = df_features[df_features["condition"] == "stim_off"]
df_features["pkg_dt"] = pd.to_datetime(df_features["pkg_dt"], utc=True).dt.tz_convert("US/Pacific")
df_features = df_features[(df_features["pkg_dt"].dt.hour >= 8) & (df_features["pkg_dt"].dt.hour <= 20)]  # exclude night time recordings
df_features["hour"] = df_features["pkg_dt"].dt.hour
df_features = df_features.drop(columns=["sub", "pkg_bk", "pkg_tremor", "pkg_dk", "pkg_dt", "condition"])
df_features.head()

print(list(df_features.columns))

plt.figure()
plt.subplot(2,1,1)
plt.plot(model_cb.predict(df_features))
plt.title("CatBoost Regression Prediction (Bradykinesia)")
plt.subplot(2,1,2)
plt.plot(model_lm.predict(df_features))
plt.title("Linear Model Regression Prediction (Dyskinesia)")
plt.tight_layout()
plt.show()

