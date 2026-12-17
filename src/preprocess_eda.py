import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Chạy chế độ lưu ảnh trực tiếp, không bật popup làm dừng script
import matplotlib.pyplot as plt
import seaborn as sns

# Thiết lập đường dẫn gốc dự án
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "6_NguoiChoi_Steam_2012-2021.csv"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

for d in [OUT_DIR, FIG_DIR, TAB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 0.8
sns.set_style("whitegrid")


def run_preprocess_and_eda():
    print("=== [BƯỚC 1] ĐỌC & KIỂM TRA CHẤT LƯỢNG DỮ LIỆU GỐC ===")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {DATA_PATH}")

    df_raw = pd.read_csv(DATA_PATH)
    print(f"- Kích thước gốc: {df_raw.shape[0]:,} dòng x {df_raw.shape[1]} cột")
    print(f"- Số tựa game duy nhất: {df_raw['gamename'].nunique():,}")
    print(f"- Dòng trùng lặp hoàn toàn: {df_raw.duplicated().sum()}")
    print(f"- Dòng trùng khóa (gamename, year, month): {df_raw.duplicated(subset=['gamename', 'year', 'month']).sum()}")

    # Xuất bảng profiling
    info_df = pd.DataFrame({
        'Cột': df_raw.columns,
        'Kiểu dữ liệu': df_raw.dtypes.astype(str).values,
        'Số giá trị thiếu': df_raw.isnull().sum().values,
        'Tỷ lệ thiếu (%)': (df_raw.isnull().mean() * 100).round(2).values,
        'Số giá trị duy nhất': df_raw.nunique().values
    })
    info_df.to_csv(TAB_DIR / "01_data_profile.csv", index=False, encoding="utf-8-sig")

    # Kiểm tra các lỗi đặc thù
    non_ascii_games = df_raw[df_raw['gamename'].astype(str).str.contains(r'[\x00-\x1f\x7f-\x9f]', regex=True)]['gamename'].nunique()
    nan_perc_rows = (df_raw['avg_peak_perc'].astype(str).str.strip() == 'NaN%').sum()
    print(f"- Game chứa ký tự điều khiển lỗi mã hóa (\\x99...): {non_ascii_games}")
    print(f"- Số dòng avg_peak_perc chứa 'NaN%': {nan_perc_rows} (peak == 0: {(df_raw['peak'] == 0).sum()})")

    # === LÀM SẠCH DỮ LIỆU ===
    df = df_raw.copy()
    df['gamename'] = df['gamename'].astype(str).apply(
        lambda x: re.sub(r'[\x00-\x1f\x7f-\x9f]', '', x).strip()
    )

    month_map = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4,
        'May': 5, 'June': 6, 'July': 7, 'August': 8,
        'September': 9, 'October': 10, 'November': 11, 'December': 12
    }
    df['month_num'] = df['month'].str.strip().map(month_map)
    df['date'] = pd.to_datetime(dict(year=df['year'], month=df['month_num'], day=1))

    df['avg_peak_perc_num'] = pd.to_numeric(
        df['avg_peak_perc'].astype(str).str.replace('%', '', regex=False).str.strip(),
        errors='coerce'
    ).fillna(0.0)

    df = df.sort_values(['gamename', 'date']).reset_index(drop=True)

    # Kiểm tra đứt gãy chuỗi thời gian
    prev_date = df.groupby('gamename')['date'].shift(1)
    df['month_diff_prev'] = (df['date'].dt.year - prev_date.dt.year) * 12 + (df['date'].dt.month - prev_date.dt.month)
    n_gap_games = df[df['month_diff_prev'] > 1]['gamename'].nunique()
    n_gap_rows = (df['month_diff_prev'] > 1).sum()
    print(f"- Khoảng thời gian: {df['date'].min().strftime('%Y-%m')} -> {df['date'].max().strftime('%Y-%m')}")
    print(f"- Số game đứt gãy chuỗi thời gian (month_diff > 1): {n_gap_games} game ({n_gap_rows} vị trí)")

    # Thống kê mô tả kèm Skewness & Ngoại lai IQR
    stats_rows = []
    for col in ['avg', 'peak', 'gain', 'avg_peak_perc_num']:
        s = df[col].dropna()
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        out_cnt = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        stats_rows.append({
            'Biến': col, 'Count': len(s), 'Mean': round(s.mean(), 2),
            'Std': round(s.std(), 2), 'Min': round(s.min(), 2),
            'Q1 (25%)': round(q1, 2), 'Median (50%)': round(med, 2),
            'Q3 (75%)': round(q3, 2), 'Max': round(s.max(), 2),
            'Skewness': round(s.skew(), 2),
            'Ngoại lai IQR (%)': round(out_cnt / len(s) * 100, 2)
        })
    pd.DataFrame(stats_rows).to_csv(TAB_DIR / "02_descriptive_stats.csv", index=False, encoding="utf-8-sig")

    # Lưu file dữ liệu sạch
    clean_path = OUT_DIR / "steam_cleaned.csv"
    df.to_csv(clean_path, index=False, encoding="utf-8-sig")
    print(f"- Đã lưu dữ liệu sạch tại: {clean_path}")

    # === VẼ 4 BIỂU ĐỒ EDA ===
    print("=== [BƯỚC 2] XUẤT BIỂU ĐỒ PHÂN TÍCH KHÁM PHÁ (EDA) ===")

    # Hình 1: Xu hướng tổng người chơi & Tính mùa vụ
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    monthly_total = df.groupby('date')['avg'].sum() / 1e6
    axes[0].plot(monthly_total.index, monthly_total.values, color='#2B5C8F', linewidth=2.2)
    axes[0].fill_between(monthly_total.index, monthly_total.values, color='#2B5C8F', alpha=0.12)
    axes[0].axvline(pd.Timestamp('2018-01-01'), color='#E69F00', linestyle=':', linewidth=1.6, label='Đỉnh PUBG (01/2018)')
    axes[0].axvline(pd.Timestamp('2020-03-01'), color='#D95F69', linestyle='--', linewidth=1.6, label='COVID-19 (03/2020)')
    axes[0].set_title('Tổng lượng người chơi đồng thời trung bình theo tháng (2012–2021)', fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('Thời gian')
    axes[0].set_ylabel('Tổng người chơi (Triệu)')
    axes[0].legend(frameon=True, facecolor='white')

    monthly_grow = df.dropna(subset=['gain']).groupby('month_num')['gain'].apply(lambda x: (x > 0).mean() * 100)
    bar_colors = ['#D95F69' if v < 40 else ('#4C9F70' if v >= 55 else '#6C8EAD') for v in monthly_grow.values]
    bars = axes[1].bar(monthly_grow.index, monthly_grow.values, color=bar_colors, width=0.68, edgecolor='white')
    axes[1].axhline(50, color='#555555', linestyle='--', linewidth=1, label='Ngưỡng 50%')
    for b in bars:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.5)
    axes[1].set_title('Tính mùa vụ: Tỷ lệ game có tăng trưởng (gain > 0) theo tháng', fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('Tháng trong năm')
    axes[1].set_ylabel('Tỷ lệ bản ghi tăng trưởng (%)')
    axes[1].set_xticks(range(1, 13))
    axes[1].set_ylim(0, 80)
    axes[1].legend(frameon=True, facecolor='white')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_trends_seasonality.png", bbox_inches='tight')
    plt.close()

    # Hình 2: Phân phối trước và sau log1p
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].hist(df['avg'], bins=50, color='#D95F69', edgecolor='white', alpha=0.85)
    axes[0].set_title(f"Phân phối gốc của biến avg (Skew = {df['avg'].skew():.2f})", fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('Số người chơi trung bình (avg)')
    axes[0].set_ylabel('Tần suất (log scale)')
    axes[0].set_yscale('log')

    log_avg_series = np.log1p(df['avg'])
    axes[1].hist(log_avg_series, bins=45, color='#2B5C8F', edgecolor='white', alpha=0.85)
    axes[1].axvline(log_avg_series.median(), color='#D95F69', linestyle='--', linewidth=1.8,
                    label=f"Trung vị gốc = {df['avg'].median():.1f} (log1p = {log_avg_series.median():.2f})")
    axes[1].set_title(f"Phân phối sau biến đổi log1p(avg) (Skew = {log_avg_series.skew():.2f})", fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('log1p(avg)')
    axes[1].set_ylabel('Tần suất')
    axes[1].legend(frameon=True, facecolor='white')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_log_transform.png", bbox_inches='tight')
    plt.close()

    # Hình 3: Ma trận tương quan & Top 10 game
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    corr_cols = ['avg', 'peak', 'gain', 'avg_peak_perc_num', 'year', 'month_num']
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, ax=axes[0])
    axes[0].set_title('Ma trận tương quan Pearson các biến số gốc', fontsize=11.5, fontweight='bold')

    top10 = df.groupby('gamename')['peak'].max().sort_values(ascending=False).head(10).sort_values()
    axes[1].barh(top10.index, top10.values / 1e6, color='#4C9F70', alpha=0.9)
    for i, v in enumerate(top10.values / 1e6):
        axes[1].text(v + 0.04, i, f'{v:.2f}M', va='center', fontsize=9)
    axes[1].set_title('Top 10 tựa game có lượng người chơi đỉnh điểm (Peak) cao nhất', fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('Số người chơi đồng thời đỉnh điểm (Triệu)')
    axes[1].set_xlim(0, 3.7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_correlation_top10.png", bbox_inches='tight')
    plt.close()

    # Hình 9 (EDA bổ sung): Vòng đời người chơi 18 tháng đầu & Độ ổn định theo năm
    df_lc = df.copy()
    df_lc['months_since_launch'] = df_lc.groupby('gamename').cumcount() + 1
    first_avg = df_lc.groupby('gamename')['avg'].transform('first')
    df_lc['retention_vs_m1'] = np.where(first_avg > 0, (df_lc['avg'] / first_avg) * 100.0, np.nan)
    start_dates = df_lc.groupby('gamename')['date'].transform('min')
    launched_df = df_lc[start_dates > pd.Timestamp('2012-07-01')]
    lc = launched_df[launched_df['months_since_launch'] <= 18].groupby('months_since_launch')['retention_vs_m1'].median()

    yr_stab = df[df['peak'] > 0].groupby('year')['avg_peak_perc_num'].agg(['median', 'mean'])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    axes[0].plot(lc.index, lc.values, marker='o', linewidth=2.2, color='#2B5C8F',
                 label='Trung vị tỷ lệ duy trì so với tháng 1 (%)')
    axes[0].axhline(100, color='#888888', linestyle=':', linewidth=1)
    label_offsets = {1: (0, 3.5), 2: (0.75, 1.0), 3: (-0.2, -5.5), 4: (0, -5.8), 6: (0, 3.8), 12: (0, 3.8), 18: (0, 3.8)}
    for m, (dx, dy) in label_offsets.items():
        v = lc.loc[m]
        axes[0].text(m + dx, v + dy, f'{v:.1f}%', ha='center', fontsize=8.5, fontweight='bold', color='#2B5C8F',
                     bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.8))
    axes[0].set_title('Vòng đời người chơi trong 18 tháng đầu (1.055 game sau 07/2012)', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Số tháng kể từ khi xuất hiện trên Steam (months_since_launch)')
    axes[0].set_ylabel('Trung vị tỷ lệ avg / avg_tháng_1 (%)')
    axes[0].set_xticks(range(1, 19))
    axes[0].set_ylim(45, 112)
    axes[0].legend(frameon=True, facecolor='white', loc='upper right')

    axes[1].plot(yr_stab.index, yr_stab['median'], marker='o', linewidth=2.2, color='#4C9F70', label='Trung vị avg_peak_perc (%)')
    axes[1].plot(yr_stab.index, yr_stab['mean'], marker='s', linewidth=1.8, linestyle='--', color='#E69F00', label='Trung bình avg_peak_perc (%)')
    axes[1].axvline(2020, color='#D95F69', linestyle='--', linewidth=1.4, label='COVID-19 (2020)')
    for yr, row in yr_stab.iterrows():
        axes[1].text(yr, row['median'] + 0.65, f"{row['median']:.1f}%", ha='center', fontsize=8.5, color='#2E6B4B',
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))
    axes[1].set_title('Xu hướng chỉ số độ ổn định người chơi (avg_peak_perc) theo năm', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Năm')
    axes[1].set_ylabel('Tỷ lệ Avg / Peak (%)')
    axes[1].set_xticks(yr_stab.index)
    axes[1].set_ylim(34, 51)
    axes[1].legend(frameon=True, facecolor='white', loc='lower right')

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig09_lifecycle_stability.png", bbox_inches='tight')
    plt.close()

    print(f"- Đã xuất xong fig01 -> fig03 và fig09 vào {FIG_DIR}\n")
    return df


if __name__ == "__main__":
    run_preprocess_and_eda()