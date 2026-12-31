import os, time, pickle, math, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
# Optional families must not prevent an unrelated selected estimator from running.
# Frozen inner-LOCO ranking is unchanged; a missing selected model fails explicitly.
import importlib.util
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from legacy.cat_compat import CatBoostRegressor
XGB_AVAILABLE=LGBM_AVAILABLE=CAT_AVAILABLE=True
RANDOM_STATE=42
BMS_MIN_AVAILABILITY=0.50
BMS_AVAILABILITY_GAMMA=2.0
BMS_EPS=1e-8
DATASET_LABEL = 'Dataset 3'

WINDOWS = {'full_27_36': 'Full 2.70-3.60 V', 'medium_32_35': 'Medium 3.20-3.50 V', 'narrow_33_345': 'Narrow 3.30-3.45 V', 'paper_335_350': 'Paper/Pmax 3.35-3.50 V', 'very_narrow_335_340': 'Very narrow 3.35-3.40 V'}

KADEM_PMAX_WINDOW = 'paper_335_350'

def safe_model_size_kb(obj):
    try:
        return float(len(pickle.dumps(obj)) / 1024.0)
    except Exception:
        return np.nan

def make_tabular_models():
    """Complete Dataset-2/3 tabular model pool used in the manuscript.
    This is not the lightweight subset. It includes Ridge, ElasticNet, SVR-RBF,
    KNN, RandomForest, ExtraTrees, HistGB, XGBoost, LightGBM, and CatBoost.
    """
    models = {}
    models["Ridge"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
    ])
    models["ElasticNet"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.001, l1_ratio=0.2, random_state=RANDOM_STATE, max_iter=10000)),
    ])
    models["SVR-RBF"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.001)),
    ])
    models["KNN"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=5, weights="distance")),
    ])
    models["RandomForest"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1
        )),
    ])
    models["ExtraTrees"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=1, random_state=RANDOM_STATE, n_jobs=1
        )),
    ])
    models["HistGB"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.03, l2_regularization=0.01, random_state=RANDOM_STATE
        )),
    ])
    if XGB_AVAILABLE:
        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=600, max_depth=3, learning_rate=0.02,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                random_state=RANDOM_STATE, objective="reg:squarederror", n_jobs=1
            )),
        ])
    if LGBM_AVAILABLE:
        models["LightGBM"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMRegressor(
                n_estimators=600, max_depth=-1, learning_rate=0.02,
                num_leaves=15, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, random_state=RANDOM_STATE, verbose=-1, n_jobs=1
            )),
        ])
    if CAT_AVAILABLE:
        models["CatBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", CatBoostRegressor(
                iterations=600, depth=4, learning_rate=0.02,
                loss_function="RMSE", random_seed=RANDOM_STATE, verbose=False, thread_count=1, allow_writing_files=False
            )),
        ])
    return models

TARGET_DERIVED_EXCLUDE = {
    'soh', 'capacity_mAh', 'capacity_Ah', 'soh_rolling_median', 'soh_delta', 'soh_outlier',
    'cycle_name', 'source_file', 'rpt_group', 'rpt_index'
}

def get_window_feature_cols(dataframe, window_name, use_cycle_number=True, use_global_temperature=True):
    cols = []
    for c in dataframe.columns:
        if c in TARGET_DERIVED_EXCLUDE:
            continue
        if c == 'cell':
            continue
        if c == 'cycle_number':
            continue
        if c.endswith('_' + window_name):
            cols.append(c)
    if use_cycle_number and 'cycle_number' in dataframe.columns:
        cols = ['cycle_number'] + cols
    if use_global_temperature:
        for c in ['temp_mean', 'temp_max', 'temp_min', 'temp_std', 'num_cycles_increment']:
            if c in dataframe.columns and c not in cols and c not in TARGET_DERIVED_EXCLUDE:
                cols.append(c)
    # Keep numeric columns only.
    cols = [c for c in cols if c in dataframe.columns and pd.api.types.is_numeric_dtype(dataframe[c])]
    if len(cols) == 0:
        raise ValueError(f'No features found for window={window_name}')
    return cols

def feature_availability(row, cols):
    vals = pd.to_numeric(row.reindex(cols), errors='coerce').to_numpy(dtype=float)
    return float(np.isfinite(vals).mean()) if len(vals) else 0.0

def fit_direct_deploy(train_df, candidate_row):
    base_models = make_tabular_models()
    cols = list(candidate_row['feature_cols'])
    model_name = candidate_row['model_name']
    model = clone(base_models[model_name])
    model.fit(train_df[cols], train_df['soh'].values.astype(float))
    return {
        'kind': 'Best-single-estimator',
        'model_name': model_name,
        'window': candidate_row['window'],
        'feature_cols': cols,
        'model': model,
        'val_rmse': float(candidate_row['inner_rmse']),
        'rank_score': float(candidate_row['rank_score']),
        'model_size_kb': safe_model_size_kb(model),
        'n_experts': 1,
    }

def fit_maw_gme_deploy(train_df, candidate_ranking, top_k=None, latency_label=False):
    base_models = make_tabular_models()
    if top_k is None:
        selected = candidate_ranking.copy()
        label = f'MAW-GME-full-{len(selected)}experts'
    else:
        selected = candidate_ranking.head(int(top_k)).copy()
        label = f'Fast-MAW-GME-K{len(selected)}'
        if latency_label:
            label += '-latency-aware'
    experts = []
    for _, r in selected.iterrows():
        cols = list(r['feature_cols'])
        model_name = r['model_name']
        model = clone(base_models[model_name])
        model.fit(train_df[cols], train_df['soh'].values.astype(float))
        size_kb = safe_model_size_kb(model)
        weight = 1.0 / (float(r['rank_score']) + BMS_EPS)
        experts.append({
            'window': r['window'],
            'model_name': model_name,
            'feature_cols': cols,
            'model': model,
            'inner_rmse': float(r['inner_rmse']),
            'rank_score': float(r['rank_score']),
            'base_weight': float(weight),
            'model_size_kb': float(size_kb),
            'n_features': int(len(cols)),
        })
    total_w = sum(e['base_weight'] for e in experts)
    for e in experts:
        e['base_weight_norm'] = float(e['base_weight'] / total_w) if total_w > 0 else 1.0 / len(experts)
    val_rmse = float(np.sum([e['inner_rmse'] * e['base_weight_norm'] for e in experts]))
    return {
        'kind': label,
        'model_name': label,
        'window': 'adaptive_windows',
        'experts': experts,
        'val_rmse': val_rmse,
        'rank_score': val_rmse,
        'model_size_kb': float(np.nansum([e['model_size_kb'] for e in experts])),
        'n_experts': int(len(experts)),
        'candidate_ranking': candidate_ranking.drop(columns=['feature_cols'], errors='ignore').copy(),
    }

def predict_direct_one(deploy, row):
    t0 = time.perf_counter()
    cols = deploy['feature_cols']
    availability = feature_availability(row, cols)
    feature_ms = (time.perf_counter() - t0) * 1000.0
    if availability < BMS_MIN_AVAILABILITY:
        return np.nan, availability, feature_ms, 0.0, 'no_measurement'
    t1 = time.perf_counter()
    X_one = pd.DataFrame([pd.to_numeric(row.reindex(cols), errors='coerce').to_numpy(dtype=float)], columns=cols)
    pred = float(np.clip(deploy['model'].predict(X_one)[0], 0.5, 1.05))
    infer_ms = (time.perf_counter() - t1) * 1000.0
    return pred, availability, feature_ms, infer_ms, 'measurement_update'

def predict_maw_one(deploy, row, allowed_windows=None):
    allowed_windows = None if allowed_windows is None else set(allowed_windows)
    t0 = time.perf_counter()
    pred_items = []
    for e in deploy['experts']:
        if allowed_windows is not None and e['window'] not in allowed_windows:
            continue
        cols = e['feature_cols']
        vals = pd.to_numeric(row.reindex(cols), errors='coerce').to_numpy(dtype=float)
        availability = float(np.isfinite(vals).mean()) if len(vals) else 0.0
        if availability < BMS_MIN_AVAILABILITY:
            continue
        dynamic_weight = e['base_weight_norm'] * (availability ** BMS_AVAILABILITY_GAMMA)
        pred_items.append((e, vals, availability, dynamic_weight))
    feature_ms = (time.perf_counter() - t0) * 1000.0
    if not pred_items:
        return np.nan, 0.0, feature_ms, 0.0, 'no_measurement'
    t1 = time.perf_counter()
    preds, weights, avails = [], [], []
    for e, vals, availability, w in pred_items:
        cols = e['feature_cols']
        X_one = pd.DataFrame([vals], columns=cols)
        try:
            p = float(np.clip(e['model'].predict(X_one)[0], 0.5, 1.05))
            preds.append(p)
            weights.append(w)
            avails.append(availability)
        except Exception as ex:
            raise RuntimeError(f"Expert prediction failed: {e['window']} {e['model_name']}") from ex
    infer_ms = (time.perf_counter() - t1) * 1000.0
    if len(preds) == 0 or np.sum(weights) <= 0:
        return np.nan, 0.0, feature_ms, infer_ms, 'no_measurement'
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    pred = float(np.sum(np.asarray(preds, dtype=float) * weights))
    return float(np.clip(pred, 0.5, 1.05)), float(np.mean(avails)), feature_ms, infer_ms, 'measurement_update'

class ScaledGPR:
    def __init__(self, n_features, random_state=42):
        self.n_features = n_features
        self.random_state = random_state
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-3, 1e3)) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1))
        # optimizer=None makes the Colab baseline fast and deterministic.
        # Set optimizer='fmin_l_bfgs_b' and n_restarts_optimizer=0 for a slower tuned sklearn GPR.
        self.model = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=random_state, optimizer=None, alpha=1e-6)
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        Xs = self.x_scaler.fit_transform(X)
        ys = self.y_scaler.fit_transform(y).ravel()
        self.model.fit(Xs, ys)
        return self
    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        Xs = self.x_scaler.transform(X)
        if return_std:
            mu_s, std_s = self.model.predict(Xs, return_std=True)
            mu = self.y_scaler.inverse_transform(mu_s.reshape(-1, 1)).ravel()
            std = std_s * float(self.y_scaler.scale_[0])
            return mu, std
        mu_s = self.model.predict(Xs)
        return self.y_scaler.inverse_transform(mu_s.reshape(-1, 1)).ravel()

def load_kadem_single_hi_table(dataframe, window_name):
    pmax_col = 'pmax_norm_' + window_name
    if pmax_col not in dataframe.columns:
        raise ValueError(f'Kadem-style pmax column not found: {pmax_col}')
    out = dataframe[['cell', 'cycle_number', 'soh', pmax_col]].copy()
    out = out.rename(columns={pmax_col: 'pmax_norm'})
    out['cycle_index'] = out['cycle_number']
    return out.sort_values(['cell', 'cycle_index']).reset_index(drop=True)

def build_transition_training_data(train_df):
    X, y = [], []
    for _, g in train_df.sort_values(['cell', 'cycle_index']).groupby('cell'):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            prev_soh = float(g.loc[i-1, 'soh'])
            prev_cycle = float(g.loc[i-1, 'cycle_index'])
            cur_cycle = float(g.loc[i, 'cycle_index'])
            du = cur_cycle - prev_cycle
            if not np.isfinite(du) or du <= 0:
                du = 1.0
            X.append([prev_soh, prev_cycle, du])
            y.append(float(g.loc[i, 'soh']))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)

def finite_jacobian_pred(pred_gpr, x, cycle, du, delta=1e-4):
    xp = np.array([[x + delta, cycle, du]], dtype=float)
    xm = np.array([[x - delta, cycle, du]], dtype=float)
    return float((pred_gpr.predict(xp)[0] - pred_gpr.predict(xm)[0]) / (2.0 * delta))

def finite_jacobian_meas(meas_gpr, x, delta=1e-4):
    xp = np.array([[x + delta]], dtype=float)
    xm = np.array([[x - delta]], dtype=float)
    return float((meas_gpr.predict(xp)[0] - meas_gpr.predict(xm)[0]) / (2.0 * delta))

def fit_kadem_gpr_ekf_models(train_df):
    Xp, yp = build_transition_training_data(train_df)
    if len(Xp) < 8:
        raise RuntimeError(f'Not enough transition samples for GPR prediction model: {len(Xp)}')
    pred_gpr = ScaledGPR(n_features=3, random_state=RANDOM_STATE).fit(Xp, yp)
    meas_df = train_df.dropna(subset=['soh', 'pmax_norm']).copy()
    if len(meas_df) < 8:
        raise RuntimeError(f'Not enough measurement samples for GPR measurement model: {len(meas_df)}')
    meas_gpr = ScaledGPR(n_features=1, random_state=RANDOM_STATE).fit(meas_df[['soh']].values, meas_df['pmax_norm'].values)
    return pred_gpr, meas_gpr

def run_kadem_gpr_ekf_on_cell(test_df, pred_gpr, meas_gpr, availability_prob=1.0, seed=42):
    rng = np.random.default_rng(seed)
    g = test_df.sort_values('cycle_index').reset_index(drop=True).copy()
    x = 1.0
    P = 0.01
    prev_cycle = float(g.loc[0, 'cycle_index']) if len(g) else 0.0
    rows = []
    for idx, row in g.iterrows():
        t0 = time.perf_counter()
        cycle = float(row['cycle_index'])
        y_true = float(row['soh'])
        z = row['pmax_norm'] if pd.notna(row['pmax_norm']) else np.nan
        if idx == 0:
            x_pred = x
            P_pred = P
        else:
            du = cycle - prev_cycle
            if not np.isfinite(du) or du <= 0:
                du = 1.0
            pred_mean, pred_std = pred_gpr.predict([[x, prev_cycle, du]], return_std=True)
            x_pred = float(np.clip(pred_mean[0], 0.5, 1.05))
            q = max(float(pred_std[0]) ** 2, 1e-7)
            F = float(finite_jacobian_pred(pred_gpr, x, prev_cycle, du))
            P_pred = F * P * F + q
        measurement_available = bool(np.isfinite(z) and (rng.random() <= availability_prob))
        if measurement_available:
            h_mean, h_std = meas_gpr.predict([[x_pred]], return_std=True)
            h_pred = float(h_mean[0])
            r = max(float(h_std[0]) ** 2, 1e-7)
            H = float(finite_jacobian_meas(meas_gpr, x_pred))
            S = H * P_pred * H + r
            K = (P_pred * H / S) if S > 0 else 0.0
            x_upd = x_pred + K * (float(z) - h_pred)
            P_upd = (1.0 - K * H) * P_pred
            mode = 'measurement_update'
        else:
            x_upd = x_pred
            P_upd = P_pred
            mode = 'prediction_only'
        x_upd = float(np.clip(x_upd, 0.5, 1.05))
        P_upd = float(max(P_upd, 1e-12))
        total_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            'dataset': DATASET_LABEL,
            'protocol': 'Kadem-style_GPR-EKF_Colab',
            'test_cell': row['cell'],
            'row_index': idx,
            'cycle_number': cycle,
            'measurement_source': f'Kadem-style GPR-EKF::{KADEM_PMAX_WINDOW}',
            'model': 'Kadem-style GPR-EKF',
            'window': KADEM_PMAX_WINDOW,
            'mode': mode,
            'availability': 1.0 if measurement_available else 0.0,
            'true_soh': y_true,
            'pred_soh': x_upd,
            'abs_error': abs(y_true - x_upd),
            'feature_assembly_time_ms': 0.0,
            'inference_time_ms': total_ms,
            'total_update_time_ms': total_ms,
            'model_size_kb': np.nan,
            'n_experts': 1,
            'measurement_val_rmse': np.nan,
        })
        x, P = x_upd, P_upd
        prev_cycle = cycle
    return pd.DataFrame(rows)
