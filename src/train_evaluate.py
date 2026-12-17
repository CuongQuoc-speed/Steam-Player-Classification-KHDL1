import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import shap

warnings.filterwarnings('ignore')

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN & GIAO DIỆN BIỂU ĐỒ
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MOD_DIR = OUT_DIR / "models"

for d in [FIG_DIR, TAB_DIR, MOD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.9,
    'axes.titleweight': 'bold',
    'font.size': 10,
    'grid.color': '#E2E8F0',
    'grid.linestyle': '--',
    'grid.linewidth': 0.7
})
sns.set_style("whitegrid")

PALETTE = {
    'navy': '#1E3A5F',
    'blue': '#3B82F6',
    'steel': '#64748B',
    'red': '#D95F69',
    'green': '#2E8B57',
    'amber': '#E69F00'
}

CLASS_MAPPING = {
    0: 'Suy giảm (< -10%)',
    1: 'Ổn định (-10% đến +10%)',
    2: 'Tăng trưởng (> +10%)'
}

FEATURES = [
    'log_avg', 'avg_peak_perc_num', 'peak_to_avg_ratio', 'pct_change_t_clip',
    'log_avg_lag1', 'log_avg_lag2', 'log_avg_lag3',
    'pct_change_lag1', 'pct_change_lag2', 'avg_peak_diff',
    'roll_mean_3m', 'roll_std_3m', 'roll_mean_6m', 'roll_std_6m', 'roll_pct_std_6m',
    'momentum_3m', 'momentum_6m',
    'game_hist_stable_rate', 'game_hist_down_rate', 'game_hist_abs_pct',
    'months_since_launch', 'ratio_to_hist_peak',
    'next_month_num', 'next_month_sin', 'next_month_cos',
    'is_major_sale_next', 'is_post_sale_next'
]


def calc_month_diff(d1, d2):
    return (d1.dt.year - d2.dt.year) * 12 + (d1.dt.month - d2.dt.month)


def build_features(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Khai phá 27 đặc trưng chuỗi thời gian tính đến hết tháng t (chống Data Leakage)."""
    df_feat = df.sort_values(['gamename', 'date']).reset_index(drop=True).copy()
    g = df_feat.groupby('gamename')

    # Kiểm soát đứt gãy chuỗi thời gian
    df_feat['diff_prev_1'] = calc_month_diff(df_feat['date'], g['date'].shift(1))
    df_feat['diff_prev_2'] = calc_month_diff(df_feat['date'], g['date'].shift(2))
    df_feat['diff_prev_3'] = calc_month_diff(df_feat['date'], g['date'].shift(3))
    df_feat['diff_next']   = calc_month_diff(g['date'].shift(-1), df_feat['date'])

    # Gán nhãn phân loại 3 lớp cho tháng kế tiếp (t -> t+1)
    df_feat['next_gain'] = g['gain'].shift(-1)
    df_feat['pct_change_next'] = np.where(
        df_feat['avg'] > 0, (df_feat['next_gain'] / df_feat['avg']) * 100.0, np.nan
    )
    df_feat['target'] = np.select(
        [
            df_feat['pct_change_next'] < -10.0,
            (df_feat['pct_change_next'] >= -10.0) & (df_feat['pct_change_next'] <= 10.0),
            df_feat['pct_change_next'] > 10.0
        ],
        [0, 1, 2], default=-1
    )

    # Nhóm A: Quy mô & biến động tháng hiện tại t
    df_feat['log_avg'] = np.log1p(df_feat['avg'])
    df_feat['peak_to_avg_ratio'] = np.where(df_feat['avg'] > 0, df_feat['peak'] / df_feat['avg'], 1.0)
    df_feat['pct_change_t'] = np.where(g['avg'].shift(1) > 0, (df_feat['gain'] / g['avg'].shift(1)) * 100.0, 0.0)
    df_feat['pct_change_t_clip'] = df_feat['pct_change_t'].clip(-100, 300)

    # Nhóm B: Độ trễ (Lag 1-3 tháng)
    df_feat['log_avg_lag1']    = g['log_avg'].shift(1)
    df_feat['log_avg_lag2']    = g['log_avg'].shift(2)
    df_feat['log_avg_lag3']    = g['log_avg'].shift(3)
    df_feat['pct_change_lag1'] = g['pct_change_t_clip'].shift(1)
    df_feat['pct_change_lag2'] = g['pct_change_t_clip'].shift(2)
    df_feat['avg_peak_diff']   = df_feat['avg_peak_perc_num'] - g['avg_peak_perc_num'].shift(1)

    # Nhóm C: Cửa sổ trượt & Động lượng (Rolling 3-6 tháng)
    df_feat['roll_mean_3m']    = g['log_avg'].transform(lambda s: s.rolling(3, min_periods=3).mean())
    df_feat['roll_std_3m']     = g['log_avg'].transform(lambda s: s.rolling(3, min_periods=3).std())
    df_feat['roll_mean_6m']    = g['log_avg'].transform(lambda s: s.rolling(6, min_periods=3).mean())
    df_feat['roll_std_6m']     = g['log_avg'].transform(lambda s: s.rolling(6, min_periods=3).std())
    df_feat['roll_pct_std_6m'] = g['pct_change_t_clip'].transform(lambda s: s.rolling(6, min_periods=3).std())
    df_feat['momentum_3m']     = df_feat['log_avg'] - df_feat['roll_mean_3m']
    df_feat['momentum_6m']     = df_feat['log_avg'] - df_feat['roll_mean_6m']

    # Nhóm D: Hồ sơ hành vi lũy kế & Vòng đời game (Expanding Window <= t)
    df_feat['is_stable_t'] = ((df_feat['pct_change_t'] >= -10) & (df_feat['pct_change_t'] <= 10)).astype(float)
    df_feat['is_down_t']   = (df_feat['pct_change_t'] < -10).astype(float)
    df_feat['game_hist_stable_rate'] = g['is_stable_t'].transform(lambda s: s.expanding(min_periods=3).mean())
    df_feat['game_hist_down_rate']   = g['is_down_t'].transform(lambda s: s.expanding(min_periods=3).mean())
    df_feat['game_hist_abs_pct']     = g['pct_change_t_clip'].transform(lambda s: s.abs().expanding(min_periods=3).mean())
    df_feat['months_since_launch']   = g.cumcount() + 1
    df_feat['expanding_max_log_avg'] = g['log_avg'].cummax()
    df_feat['ratio_to_hist_peak']    = df_feat['log_avg'] / (df_feat['expanding_max_log_avg'] + 1e-5)

    # Nhóm E: Mùa vụ chu kỳ & Lịch Steam Sale tháng t+1
    df_feat['next_month_num']     = (df_feat['month_num'] % 12) + 1
    df_feat['next_month_sin']     = np.sin(2 * np.pi * df_feat['next_month_num'] / 12)
    df_feat['next_month_cos']     = np.cos(2 * np.pi * df_feat['next_month_num'] / 12)
    df_feat['is_major_sale_next'] = df_feat['next_month_num'].isin([6, 7, 11, 12, 1]).astype(int)
    df_feat['is_post_sale_next']  = df_feat['next_month_num'].isin([2, 8, 9]).astype(int)

    if not require_target:
        valid_mask = (
            (df_feat['diff_prev_1'] == 1) &
            (df_feat['diff_prev_2'] == 2) &
            (df_feat['diff_prev_3'] == 3)
        )
        return df_feat[valid_mask].dropna(subset=FEATURES).reset_index(drop=True)

    valid_mask = (
        (df_feat['diff_next'] == 1) &
        (df_feat['diff_prev_1'] == 1) &
        (df_feat['diff_prev_2'] == 2) &
        (df_feat['diff_prev_3'] == 3) &
        (df_feat['target'] != -1)
    )
    return df_feat[valid_mask].dropna(subset=FEATURES + ['target']).reset_index(drop=True)


def get_models():
    return {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Random Forest': RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
        'HistGradientBoosting': HistGradientBoostingClassifier(
            max_iter=300, max_depth=8, learning_rate=0.05, random_state=42
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='multi:softprob', num_class=3,
            eval_metric='mlogloss', random_state=42, n_jobs=-1
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='multiclass', num_class=3,
            random_state=42, n_jobs=-1, verbose=-1
        )
    }


def run_train_and_evaluate(df_clean: pd.DataFrame = None):
    print("=== [BƯỚC 3] KHAI PHÁ 27 ĐẶC TRƯNG & GÁN NHÃN 3 LỚP ===")
    if df_clean is None:
        df_clean = pd.read_csv(OUT_DIR / "steam_cleaned.csv", parse_dates=['date'])

    df_model = build_features(df_clean, require_target=True)
    print(f"- Số đặc trưng: {len(FEATURES)} | Số mẫu hợp lệ sau lọc đứt gãy: {len(df_model):,}")

    # Xuất dữ liệu sạch Tầng 2 (sẵn sàng huấn luyện, làm tròn 4 chữ số thập phân)
    export_cols = ['gamename', 'date', 'year', 'month_num'] + FEATURES + ['pct_change_next', 'target']
    df_export = df_model[export_cols].copy()
    df_export['target_label'] = df_export['target'].map(CLASS_MAPPING)
    float_cols = df_export.select_dtypes(include=['float64', 'float32']).columns
    df_export[float_cols] = df_export[float_cols].round(4)
    model_ready_path = OUT_DIR / "steam_model_ready.csv"
    df_export.to_csv(model_ready_path, index=False, encoding="utf-8-sig")
    print(f"- Đã lưu dữ liệu Tầng 2 tại: {model_ready_path}")

    # --- HÌNH 4: PHÂN BỐ NHÃN 3 LỚP (TOÀN TẬP & TRAIN VS TEST) ---
    class_labels = ['Suy giảm\n(< -10%)', 'Ổn định\n(-10% đến +10%)', 'Tăng trưởng\n(> +10%)']
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    total_cnt = df_model['target'].value_counts().sort_index()
    bars = axes[0].bar(class_labels, total_cnt.values,
                       color=[PALETTE['red'], PALETTE['steel'], PALETTE['green']],
                       width=0.52, edgecolor='white', linewidth=1.2)
    for b in bars:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 550,
                     f'{int(h):,}\n({h/len(df_model)*100:.1f}%)',
                     ha='center', va='bottom', fontweight='bold', fontsize=9.5)
    axes[0].set_title(f'Phân bố nhãn 3 lớp trên toàn tập mô hình ({len(df_model):,} mẫu)', pad=12)
    axes[0].set_ylabel('Số mẫu')
    axes[0].set_ylim(0, 34500)
    sns.despine(ax=axes[0])

    tr_pct = df_model[df_model['year'] <= 2019]['target'].value_counts(normalize=True).sort_index() * 100
    te_pct = df_model[df_model['year'] >= 2020]['target'].value_counts(normalize=True).sort_index() * 100
    x, w = np.arange(3), 0.34
    b1 = axes[1].bar(x - w / 2, tr_pct.values, w, label='Train (2012–2019)', color=PALETTE['navy'], edgecolor='white')
    b2 = axes[1].bar(x + w / 2, te_pct.values, w, label='Test (2020–2021 - COVID)', color=PALETTE['amber'], edgecolor='white')
    for grp in [b1, b2]:
        for b in grp:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.8, f'{h:.1f}%',
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_labels)
    axes[1].set_ylabel('Tỷ lệ (%)')
    axes[1].set_ylim(0, 46)
    axes[1].set_title('So sánh phân bố nhãn: Giai đoạn Train vs Test (Data Drift)', pad=12)
    axes[1].legend(frameon=True, facecolor='white', loc='upper right')
    sns.despine(ax=axes[1])

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig04_target_distribution.png", bbox_inches='tight')
    plt.close()

    # ==========================================
    # BƯỚC 4: CHIA TẬP THEO THỜI GIAN & HUẤN LUYỆN
    # ==========================================
    print("=== [BƯỚC 4] HUẤN LUYỆN & ĐÁNH GIÁ 6 MÔ HÌNH ===")
    train_df = df_model[df_model['year'] <= 2019]
    test_df  = df_model[df_model['year'] >= 2020]
    X_train, y_train = train_df[FEATURES], train_df['target']
    X_test, y_test   = test_df[FEATURES], test_df['target']

    train_pre = df_model[df_model['year'] <= 2018]
    val_2019  = df_model[df_model['year'] == 2019]
    X_tr_pre, y_tr_pre = train_pre[FEATURES], train_pre['target']
    X_val19, y_val19   = val_2019[FEATURES], val_2019['target']

    results = []
    trained_models = {}

    pred_maj_test  = np.full(len(y_test), y_train.mode()[0])
    pred_maj_val19 = np.full(len(y_val19), y_tr_pre.mode()[0])
    results.append({
        'Mô hình': 'Majority Baseline',
        'Val 2019 Acc (%)': round(accuracy_score(y_val19, pred_maj_val19) * 100, 2),
        'Val 2019 Macro-F1 (%)': round(f1_score(y_val19, pred_maj_val19, average='macro') * 100, 2),
        'Test 2020-21 Acc (%)': round(accuracy_score(y_test, pred_maj_test) * 100, 2),
        'Test 2020-21 Macro-F1 (%)': round(f1_score(y_test, pred_maj_test, average='macro') * 100, 2),
        'Test 2020-21 Weighted-F1 (%)': round(f1_score(y_test, pred_maj_test, average='weighted') * 100, 2)
    })

    models_main = get_models()
    models_pre  = get_models()

    for name in models_main.keys():
        print(f"  -> Đang huấn luyện {name}...")
        m_pre = models_pre[name]
        m_pre.fit(X_tr_pre, y_tr_pre)
        p_val19 = m_pre.predict(X_val19)

        m_main = models_main[name]
        m_main.fit(X_train, y_train)
        p_test = m_main.predict(X_test)
        trained_models[name] = (m_main, p_test)

        results.append({
            'Mô hình': name,
            'Val 2019 Acc (%)': round(accuracy_score(y_val19, p_val19) * 100, 2),
            'Val 2019 Macro-F1 (%)': round(f1_score(y_val19, p_val19, average='macro') * 100, 2),
            'Test 2020-21 Acc (%)': round(accuracy_score(y_test, p_test) * 100, 2),
            'Test 2020-21 Macro-F1 (%)': round(f1_score(y_test, p_test, average='macro') * 100, 2),
            'Test 2020-21 Weighted-F1 (%)': round(f1_score(y_test, p_test, average='weighted') * 100, 2)
        })

    res_df = pd.DataFrame(results).sort_values('Test 2020-21 Macro-F1 (%)', ascending=False).reset_index(drop=True)
    res_df.to_csv(TAB_DIR / "03_model_comparison.csv", index=False, encoding="utf-8-sig")

    print("\n=== BẢNG SO SÁNH HIỆU NĂNG ===")
    print(res_df.to_string(index=False))

    best_name = res_df.iloc[0]['Mô hình']
    best_model, best_preds = trained_models[best_name]
    print(f"\n>>> MÔ HÌNH TỐT NHẤT (TEST 2020-2021): {best_name}")
    print(classification_report(
        y_test, best_preds,
        target_names=[CLASS_MAPPING[0], CLASS_MAPPING[1], CLASS_MAPPING[2]]
    ))

    # ==========================================
    # BƯỚC 5: XUẤT BIỂU ĐỒ ĐÁNH GIÁ, DATA DRIFT & SHAP
    # ==========================================
    print("=== [BƯỚC 5] XUẤT CONFUSION MATRIX, DATA DRIFT & SHAP ===")

    # --- HÌNH 5: SO SÁNH MÔ HÌNH & MA TRẬN NHẦM LẪN ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    plot_df = res_df[res_df['Mô hình'] != 'Majority Baseline'].iloc[::-1]
    y_pos, h = np.arange(len(plot_df)), 0.35

    axes[0].barh(y_pos + h / 2, plot_df['Val 2019 Macro-F1 (%)'], h,
                 label='Val 2019 (Tiền COVID-19)', color=PALETTE['navy'], edgecolor='white')
    axes[0].barh(y_pos - h / 2, plot_df['Test 2020-21 Macro-F1 (%)'], h,
                 label='Test 2020–2021 (COVID-19)', color=PALETTE['amber'], edgecolor='white')
    for i, (v19, v20) in enumerate(zip(plot_df['Val 2019 Macro-F1 (%)'], plot_df['Test 2020-21 Macro-F1 (%)'])):
        axes[0].text(v19 + 0.7, i + h / 2, f'{v19:.2f}%', va='center', fontsize=8.8, fontweight='bold', color=PALETTE['navy'])
        axes[0].text(v20 + 0.7, i - h / 2, f'{v20:.2f}%', va='center', fontsize=8.8, fontweight='bold', color='#B45309')
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df['Mô hình'], fontweight='bold')
    axes[0].set_xlabel('Macro-F1 (%)')
    axes[0].set_xlim(0, 68)
    axes[0].set_title('So sánh Macro-F1 giữa các mô hình (2019 vs 2020–2021)', pad=30)
    axes[0].legend(frameon=True, facecolor='white', loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9)
    sns.despine(ax=axes[0])

    cm = confusion_matrix(y_test, best_preds)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot_labels = np.array([[f'{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)' for j in range(3)] for i in range(3)])
    sns.heatmap(
        cm_pct, annot=annot_labels, fmt='', cmap='Blues', linewidths=1.2, linecolor='white',
        xticklabels=['Suy giảm', 'Ổn định', 'Tăng trưởng'],
        yticklabels=['Suy giảm', 'Ổn định', 'Tăng trưởng'],
        ax=axes[1], cbar_kws={'label': 'Tỷ lệ theo hàng (%)'}
    )
    axes[1].set_title(f'Ma trận nhầm lẫn - {best_name} (Test 2020–2021)', pad=16)
    axes[1].set_xlabel('Nhãn dự đoán')
    axes[1].set_ylabel('Nhãn thực tế')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig05_model_comparison_cm.png", bbox_inches='tight')
    plt.close()

    # --- HÌNH 6: PHÂN TÍCH DATA DRIFT THEO TỪNG THÁNG ---
    test_eval = test_df[['date', 'target']].copy()
    test_eval['pred'] = best_preds
    test_eval['correct'] = (test_eval['target'] == test_eval['pred']).astype(int)
    monthly_perf = test_eval.groupby('date').agg(
        acc=('correct', lambda s: s.mean() * 100),
        macro_f1=('target', lambda s: f1_score(s, test_eval.loc[s.index, 'pred'], average='macro') * 100)
    )

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.axvspan(pd.Timestamp('2020-01-20'), pd.Timestamp('2020-03-15'),
               color='#FEE2E2', alpha=0.55, label='Vùng cú sốc giãn cách COVID-19')
    ax.plot(monthly_perf.index, monthly_perf['acc'], marker='o', linewidth=2.3,
            color=PALETTE['navy'], label='Accuracy (%)')
    ax.plot(monthly_perf.index, monthly_perf['macro_f1'], marker='s', linewidth=2.1,
            color=PALETTE['red'], label='Macro-F1 (%)')
    ax.axvline(pd.Timestamp('2020-02-01'), color=PALETTE['amber'], linestyle='--', linewidth=1.6,
               label='Mốc 02/2020 → Dự báo 03/2020')
    for dt, row in monthly_perf.iterrows():
        xytext = (18, 10) if dt == pd.Timestamp('2020-02-01') else (0, 10)
        ax.annotate(
            f"{row['acc']:.1f}%",
            xy=(dt, row['acc']),
            xytext=xytext,
            textcoords='offset points',
            ha='center', fontsize=8.5, fontweight='bold', color=PALETTE['navy'],
            bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='#CBD5E1', alpha=0.9)
        )
    ax.set_title(f'Biến động hiệu năng {best_name} theo từng tháng trên tập Test (Data Drift)', pad=12)
    ax.set_xlabel('Tháng gốc (t → dự báo t+1)')
    ax.set_ylabel('Hiệu năng (%)')
    ax.set_ylim(18, 76)
    ax.legend(frameon=True, facecolor='white', loc='lower right', ncol=2, fontsize=8.8)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig06_monthly_data_drift.png", bbox_inches='tight')
    plt.close()

    # --- HÌNH 7 & 8: FEATURE IMPORTANCE & SHAP ---
    shap_model_name = best_name if best_name in ['LightGBM', 'XGBoost', 'Random Forest'] else 'LightGBM'
    shap_model = trained_models[shap_model_name][0]

    fi = pd.Series(shap_model.feature_importances_, index=FEATURES).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    bars_fi = ax.barh(fi.index, fi.values, color=PALETTE['navy'], alpha=0.92, edgecolor='white')
    for b in bars_fi:
        w_val = b.get_width()
        ax.text(w_val + fi.max() * 0.012, b.get_y() + b.get_height() / 2,
                f'{w_val:.3f}', va='center', fontsize=8.5, color='#334155')
    ax.set_xlim(0, fi.max() * 1.13)
    ax.set_title(f'Top 15 đặc trưng quan trọng nhất ({shap_model_name})', pad=12)
    ax.set_xlabel('Mức độ quan trọng (Feature Importance)')
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig07_feature_importance.png", bbox_inches='tight')
    plt.close()

    X_shap = X_test.sample(n=min(2000, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        mean_abs_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        mean_abs_shap = np.mean(np.abs(shap_values), axis=2)
    else:
        mean_abs_shap = np.abs(shap_values)

    shap_imp = pd.Series(mean_abs_shap.mean(axis=0), index=FEATURES).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    bars_sh = ax.barh(shap_imp.index, shap_imp.values, color=PALETTE['green'], alpha=0.92, edgecolor='white')
    for b in bars_sh:
        w_val = b.get_width()
        ax.text(w_val + shap_imp.max() * 0.012, b.get_y() + b.get_height() / 2,
                f'{w_val:.4f}', va='center', fontsize=8.5, color='#1E293B')
    ax.set_xlim(0, shap_imp.max() * 1.14)
    ax.set_title(f'Đóng góp trung bình tuyệt đối theo SHAP - {shap_model_name}', pad=12)
    ax.set_xlabel('Mean(|SHAP value|) trên 3 lớp phân loại')
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig08_shap_importance.png", bbox_inches='tight')
    plt.close()

    pd.DataFrame({
        'Feature': shap_imp.index[::-1],
        'Mean_Abs_SHAP': shap_imp.values[::-1].round(4)
    }).to_csv(TAB_DIR / "04_top15_shap_features.csv", index=False, encoding="utf-8-sig")

    # Lưu model artifact
    joblib.dump({
        'model_name': best_name,
        'model': best_model,
        'features': FEATURES,
        'class_mapping': CLASS_MAPPING
    }, MOD_DIR / "steam_best_classifier.pkl")

    print(f"- Đã lưu toàn bộ 9 hình, 4 bảng CSV, steam_model_ready.csv và mô hình .pkl trong: {OUT_DIR}")


if __name__ == "__main__":
    run_train_and_evaluate()