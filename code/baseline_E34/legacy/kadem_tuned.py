import numpy as np,pandas as pd,time,pickle
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,ConstantKernel,WhiteKernel
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
P0 = 0.01

DELTA_JAC = 1e-4

Q_FLOOR = 1e-7

R_FLOOR = 1e-7

CLIP_SOH = (0.0, 1.05)

def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}
    return {
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else np.nan,
    }

def build_transition_training_data(train_df):
    X, y = [], []
    for cell, g in train_df.groupby('cell', sort=False):
        g = g.sort_values('cycle_index').dropna(subset=['soh', 'cycle_index']).reset_index(drop=True)
        if len(g) < 2:
            continue
        cycles = g['cycle_index'].values.astype(float)
        sohs = g['soh'].values.astype(float)
        for i in range(1, len(g)):
            u_prev = cycles[i-1]
            du = cycles[i] - cycles[i-1]
            if not np.isfinite(du) or du <= 0:
                # Some datasets may have repeated/irregular indices; use a small positive step.
                du = 1.0
            X.append([sohs[i-1], u_prev, du])
            y.append(sohs[i])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)

def make_gpr(n_features, random_state=42):
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=np.ones(n_features), length_scale_bounds=(1e-3, 1e3)
    ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e1))
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        alpha=1e-8,
        n_restarts_optimizer=2,
        random_state=random_state,
    )

class ScaledGPR:
    def __init__(self, n_features, random_state=42):
        self.scaler = StandardScaler()
        self.model = make_gpr(n_features, random_state=random_state)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler.fit(X)
        Xs = self.scaler.transform(X)
        self.model.fit(Xs, y)
        return self

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs, return_std=return_std)

def finite_jacobian_pred(pred_gpr, x, u_prev, du, delta=DELTA_JAC):
    xp = min(CLIP_SOH[1], x + delta)
    xm = max(CLIP_SOH[0], x - delta)
    yp = float(pred_gpr.predict([[xp, u_prev, du]])[0])
    ym = float(pred_gpr.predict([[xm, u_prev, du]])[0])
    denom = max(1e-12, xp - xm)
    return (yp - ym) / denom

def finite_jacobian_meas(meas_gpr, x, delta=DELTA_JAC):
    xp = min(CLIP_SOH[1], x + delta)
    xm = max(CLIP_SOH[0], x - delta)
    yp = float(meas_gpr.predict([[xp]])[0])
    ym = float(meas_gpr.predict([[xm]])[0])
    denom = max(1e-12, xp - xm)
    return (yp - ym) / denom

def fit_kadem_gpr_ekf_models(train_df, random_state=42):
    # Prediction/transition GPR: [previous SoH estimate, previous cycle/EFC proxy, delta cycle] -> current SoH
    Xp, yp = build_transition_training_data(train_df)
    if len(Xp) < 8:
        raise RuntimeError(f'Not enough transition samples for GPR prediction model: {len(Xp)}')
    pred_gpr = ScaledGPR(n_features=3, random_state=random_state).fit(Xp, yp)

    # Measurement GPR: SoH -> normalized Pmax.
    meas_df = train_df.dropna(subset=['soh', 'pmax_norm']).copy()
    if len(meas_df) < 8:
        raise RuntimeError(f'Not enough measurement samples for GPR measurement model: {len(meas_df)}')
    Xm = meas_df[['soh']].values.astype(float)
    ym = meas_df['pmax_norm'].values.astype(float)
    meas_gpr = ScaledGPR(n_features=1, random_state=random_state).fit(Xm, ym)
    return pred_gpr, meas_gpr

def run_kadem_gpr_ekf_on_cell(test_df, pred_gpr, meas_gpr, availability_prob=1.0, seed=42):
    rng = np.random.default_rng(seed)
    g = test_df.sort_values('cycle_index').reset_index(drop=True).copy()
    if len(g) == 0:
        return pd.DataFrame(), {}

    # Initial SoH is assumed to be known from beginning-of-life calibration.
    x = 1.0
    P = P0
    prev_cycle = float(g.loc[0, 'cycle_index'])

    rows = []
    update_times_ms = []

    for idx, row in g.iterrows():
        t0 = time.perf_counter()
        cycle = float(row['cycle_index'])
        y_true = float(row['soh'])
        z = row['pmax_norm'] if pd.notna(row['pmax_norm']) else np.nan

        if idx == 0:
            x_pred = x
            P_pred = P
            q = np.nan
            F = np.nan
        else:
            du = cycle - prev_cycle
            if not np.isfinite(du) or du <= 0:
                du = 1.0
            # Prediction step.
            pred_mean, pred_std = pred_gpr.predict([[x, prev_cycle, du]], return_std=True)
            x_pred = float(pred_mean[0])
            q = max(float(pred_std[0]) ** 2, Q_FLOOR)
            F = float(finite_jacobian_pred(pred_gpr, x, prev_cycle, du))
            P_pred = F * P * F + q
            x_pred = float(np.clip(x_pred, CLIP_SOH[0], CLIP_SOH[1]))

        measurement_available = bool(np.isfinite(z) and (rng.random() <= availability_prob))
        if measurement_available:
            h_mean, h_std = meas_gpr.predict([[x_pred]], return_std=True)
            h_pred = float(h_mean[0])
            r = max(float(h_std[0]) ** 2, R_FLOOR)
            H = float(finite_jacobian_meas(meas_gpr, x_pred))
            S = H * P_pred * H + r
            K = (P_pred * H / S) if S > 0 else 0.0
            x_upd = x_pred + K * (float(z) - h_pred)
            P_upd = (1.0 - K * H) * P_pred
            mode = 'measurement_update'
        else:
            h_pred = np.nan
            r = np.nan
            H = np.nan
            K = 0.0
            x_upd = x_pred
            P_upd = P_pred
            mode = 'prediction_only'

        x_upd = float(np.clip(x_upd, CLIP_SOH[0], CLIP_SOH[1]))
        P_upd = float(max(P_upd, 1e-12))

        t1 = time.perf_counter()
        update_ms = (t1 - t0) * 1000.0
        update_times_ms.append(update_ms)

        rows.append({
            'cell': row['cell'],
            'cycle_index': cycle,
            'y_true': y_true,
            'soh_pred': x_upd,
            'abs_error': abs(y_true - x_upd),
            'pmax_norm': z,
            'availability_prob': availability_prob,
            'measurement_available': measurement_available,
            'mode': mode,
            'x_pred_prior': x_pred,
            'P_pred': P_pred,
            'P_updated': P_upd,
            'q_from_gpr': q,
            'r_from_gpr': r,
            'F': F,
            'H': H,
            'K': K,
            'h_pred': h_pred,
            'update_time_ms': update_ms,
        })

        x, P = x_upd, P_upd
        prev_cycle = cycle

    pred_df = pd.DataFrame(rows)
    m = regression_metrics(pred_df['y_true'], pred_df['soh_pred'])
    m.update({
        'n_updates': int((pred_df['mode'] == 'measurement_update').sum()),
        'n_prediction_only': int((pred_df['mode'] == 'prediction_only').sum()),
        'mean_update_time_ms': float(np.mean(update_times_ms)) if update_times_ms else np.nan,
        'median_update_time_ms': float(np.median(update_times_ms)) if update_times_ms else np.nan,
        'p95_update_time_ms': float(np.percentile(update_times_ms, 95)) if update_times_ms else np.nan,
    })
    return pred_df, m
