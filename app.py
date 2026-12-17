from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# CẤU HÌNH TRANG & ĐƯỜNG DẪN
# ==========================================
st.set_page_config(
    page_title="Steam Player Analytics & 3-Class Classification",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MOD_DIR = OUT_DIR / "models"

CLEAN_PATH = OUT_DIR / "steam_cleaned.csv"
MODEL_PATH = MOD_DIR / "steam_best_classifier.pkl"


# ==========================================
# TẢI DỮ LIỆU & MÔ HÌNH (CÓ CACHE)
# ==========================================
@st.cache_data
def load_clean_data():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["date"])
    return df


@st.cache_data
def load_tables():
    tables = {}
    mapping = {
        "profile": "01_data_profile.csv",
        "desc": "02_descriptive_stats.csv",
        "compare": "03_model_comparison.csv",
        "shap": "04_top15_shap_features.csv"
    }
    for key, fname in mapping.items():
        fpath = TAB_DIR / fname
        if fpath.exists():
            tables[key] = pd.read_csv(fpath)
    return tables


@st.cache_resource
def load_model_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def build_inference_features(df: pd.DataFrame, feature_list: list) -> pd.DataFrame:
    """Tạo đúng 27 đặc trưng chuỗi thời gian tính đến thời điểm t (không cần nhãn t+1)."""
    d = df.sort_values(["gamename", "date"]).reset_index(drop=True).copy()
    g = d.groupby("gamename")

    def mdiff(d1, d2):
        return (d1.dt.year - d2.dt.year) * 12 + (d1.dt.month - d2.dt.month)

    d["diff_prev_1"] = mdiff(d["date"], g["date"].shift(1))
    d["diff_prev_2"] = mdiff(d["date"], g["date"].shift(2))
    d["diff_prev_3"] = mdiff(d["date"], g["date"].shift(3))

    # Nhóm A
    d["log_avg"] = np.log1p(d["avg"])
    d["peak_to_avg_ratio"] = np.where(d["avg"] > 0, d["peak"] / d["avg"], 1.0)
    d["pct_change_t"] = np.where(g["avg"].shift(1) > 0, (d["gain"] / g["avg"].shift(1)) * 100.0, 0.0)
    d["pct_change_t_clip"] = d["pct_change_t"].clip(-100, 300)

    # Nhóm B
    d["log_avg_lag1"] = g["log_avg"].shift(1)
    d["log_avg_lag2"] = g["log_avg"].shift(2)
    d["log_avg_lag3"] = g["log_avg"].shift(3)
    d["pct_change_lag1"] = g["pct_change_t_clip"].shift(1)
    d["pct_change_lag2"] = g["pct_change_t_clip"].shift(2)
    d["avg_peak_diff"] = d["avg_peak_perc_num"] - g["avg_peak_perc_num"].shift(1)

    # Nhóm C
    d["roll_mean_3m"] = g["log_avg"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    d["roll_std_3m"] = g["log_avg"].transform(lambda s: s.rolling(3, min_periods=3).std())
    d["roll_mean_6m"] = g["log_avg"].transform(lambda s: s.rolling(6, min_periods=3).mean())
    d["roll_std_6m"] = g["log_avg"].transform(lambda s: s.rolling(6, min_periods=3).std())
    d["roll_pct_std_6m"] = g["pct_change_t_clip"].transform(lambda s: s.rolling(6, min_periods=3).std())
    d["momentum_3m"] = d["log_avg"] - d["roll_mean_3m"]
    d["momentum_6m"] = d["log_avg"] - d["roll_mean_6m"]

    # Nhóm D
    d["is_stable_t"] = ((d["pct_change_t"] >= -10) & (d["pct_change_t"] <= 10)).astype(float)
    d["is_down_t"] = (d["pct_change_t"] < -10).astype(float)
    d["game_hist_stable_rate"] = g["is_stable_t"].transform(lambda s: s.expanding(min_periods=3).mean())
    d["game_hist_down_rate"] = g["is_down_t"].transform(lambda s: s.expanding(min_periods=3).mean())
    d["game_hist_abs_pct"] = g["pct_change_t_clip"].transform(lambda s: s.abs().expanding(min_periods=3).mean())
    d["months_since_launch"] = g.cumcount() + 1
    d["expanding_max_log_avg"] = g["log_avg"].cummax()
    d["ratio_to_hist_peak"] = d["log_avg"] / (d["expanding_max_log_avg"] + 1e-5)

    # Nhóm E
    d["next_month_num"] = (d["month_num"] % 12) + 1
    d["next_month_sin"] = np.sin(2 * np.pi * d["next_month_num"] / 12)
    d["next_month_cos"] = np.cos(2 * np.pi * d["next_month_num"] / 12)
    d["is_major_sale_next"] = d["next_month_num"].isin([6, 7, 11, 12, 1]).astype(int)
    d["is_post_sale_next"] = d["next_month_num"].isin([2, 8, 9]).astype(int)

    valid_mask = (d["diff_prev_1"] == 1) & (d["diff_prev_2"] == 2) & (d["diff_prev_3"] == 3)
    return d[valid_mask].dropna(subset=feature_list).reset_index(drop=True)


# Kiểm tra đã chạy main.py chưa
if not CLEAN_PATH.exists() or not MODEL_PATH.exists():
    st.error("Chưa tìm thấy dữ liệu sạch hoặc file mô hình trong `outputs/`. Hãy chạy `python src/main.py` trước.")
    st.stop()

df = load_clean_data()
tables = load_tables()
artifact = load_model_artifact()
model = artifact["model"]
FEATURES = artifact["features"]
BEST_MODEL_NAME = artifact["model_name"]
CLASS_MAP = artifact["class_mapping"]

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("🎮 Steam Analytics KHDL 1")
st.sidebar.markdown(
    "**Đề tài:** Phân tích dữ liệu và phân loại trạng thái biến động lượng người chơi "
    "của các tựa game trên Steam (2012–2021)"
)
st.sidebar.divider()
st.sidebar.markdown(f"**Mô hình tối ưu:** `{BEST_MODEL_NAME}`")
st.sidebar.markdown(f"**Số đặc trưng:** `{len(FEATURES)}` đặc trưng chuỗi thời gian")
st.sidebar.markdown("**Phân loại 3 lớp (t → t+1):**")
st.sidebar.markdown(
    "- 🔴 **Suy giảm:** `< -10%`\n"
    "- 🔵 **Ổn định:** `-10% đến +10%`\n"
    "- 🟢 **Tăng trưởng:** `> +10%`"
)

# ==========================================
# TIÊU ĐỀ CHÍNH & 4 TAB
# ==========================================
st.title("Phân tích dữ liệu & Phân loại trạng thái biến động người chơi Steam (2012–2021)")
st.caption("Sản phẩm trực quan hóa dữ liệu khám phá (EDA) và mô phỏng dự báo 3 lớp bằng Học máy chuỗi thời gian")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Tổng quan & Tiền xử lý",
    "2. Phân tích khám phá (EDA)",
    "3. Đánh giá mô hình & Data Drift",
    "4. Demo Dự báo & Giả lập"
])

# ------------------------------------------
# TAB 1: TỔNG QUAN & TIỀN XỬ LÝ
# ------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số bản ghi", f"{len(df):,}")
    c2.metric("Số tựa game duy nhất", f"{df['gamename'].nunique():,}")
    c3.metric("Giai đoạn dữ liệu", "07/2012 – 02/2021")
    c4.metric("Mẫu mô hình hợp lệ", "78,351")

    st.subheader("Tóm tắt 6 vấn đề chất lượng dữ liệu đã phát hiện & xử lý")
    qa_df = pd.DataFrame([
        ["Khuyết giá trị ở `gain`", "1.258 dòng NaN (100% ở tháng đầu tiên của từng game)", "Giữ nguyên logic lịch sử, chỉ lọc khi tính độ trễ 3 tháng"],
        ["Lỗi định dạng `avg_peak_perc`", "Kiểu chuỗi dính `%` và 156 dòng `'NaN%'` tại `peak = 0`", "Bỏ `%`, ép kiểu `float`, gán `0.0` cho 156 dòng `peak = 0`"],
        ["Lỗi mã hóa ký tự tên game", "63 tựa game chứa ký tự điều khiển (`\\x99`, VD: HITMAN 2)", "Chuẩn hóa chuỗi bằng Regex loại bỏ ký tự điều khiển"],
        ["Đứt gãy chuỗi thời gian", "74 tựa game khuyết tháng giữa chừng (99 vị trí)", "Kiểm tra điều kiện liên tiếp chặt `month_diff == 1`"],
        ["Phân phối lệch phải cực nặng", "`avg` Skew = 25,35; 13,4% ngoại lai theo quy tắc IQR", "Giữ lại game top, biến đổi `log1p(avg)` giảm Skew về 0,17"],
        ["Đa cộng tuyến rất cao", "Tương quan Pearson giữa `avg` và `peak` đạt r = 0,988", "Dùng `log1p(avg)` kết hợp tỷ số `avg_peak_perc` và `peak/avg`"]
    ], columns=["Vấn đề phát hiện", "Thực trạng đo được", "Giải pháp tiền xử lý"])
    st.dataframe(qa_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Hồ sơ dữ liệu gốc (`01_data_profile.csv`)**")
        if "profile" in tables:
            st.dataframe(tables["profile"], use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Thống kê mô tả các biến số (`02_descriptive_stats.csv`)**")
        if "desc" in tables:
            st.dataframe(tables["desc"], use_container_width=True, hide_index=True)

    fig02 = FIG_DIR / "fig02_log_transform.png"
    if fig02.exists():
        st.subheader("Hiệu quả biến đổi log1p giảm độ lệch phân phối")
        st.image(str(fig02), use_container_width=True)

# ------------------------------------------
# TAB 2: PHÂN TÍCH KHÁM PHÁ (EDA) TƯƠNG TÁC
# ------------------------------------------
with tab2:
    st.subheader("1. Xu hướng hệ sinh thái & Tính mùa vụ Steam Sale")
    yr_range = st.slider("Chọn giai đoạn năm khảo sát:", 2012, 2021, (2012, 2021))
    df_f = df[(df["year"] >= yr_range[0]) & (df["year"] <= yr_range[1])]

    col1, col2 = st.columns(2)
    with col1:
        monthly_sum = df_f.groupby("date", as_index=False)["avg"].sum()
        monthly_sum["avg_M"] = monthly_sum["avg"] / 1e6
        fig_trend = px.area(
            monthly_sum, x="date", y="avg_M",
            title="Tổng lượng người chơi đồng thời trung bình (Triệu)",
            labels={"date": "Thời gian", "avg_M": "Người chơi (Triệu)"},
            color_discrete_sequence=["#2B5C8F"]
        )
        fig_trend.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        season = df_f.dropna(subset=["gain"]).groupby("month_num", as_index=False).agg(
            pct_grow=("gain", lambda s: round((s > 0).mean() * 100, 1)),
            median_gain=("gain", "median")
        )
        season["Nhóm mùa vụ"] = np.where(
            season["pct_grow"] >= 55, "Tháng Sale / Nghỉ lễ (Tăng mạnh)",
            np.where(season["pct_grow"] < 40, "Tháng hậu Sale (Suy giảm)", "Trung tính")
        )
        fig_season = px.bar(
            season, x="month_num", y="pct_grow", color="Nhóm mùa vụ", text="pct_grow",
            title="Tính mùa vụ: Tỷ lệ game có tăng trưởng (gain > 0) theo tháng",
            labels={"month_num": "Tháng", "pct_grow": "Tỷ lệ tăng trưởng (%)"},
            color_discrete_map={
                "Tháng Sale / Nghỉ lễ (Tăng mạnh)": "#4C9F70",
                "Tháng hậu Sale (Suy giảm)": "#D95F69",
                "Trung tính": "#6C8EAD"
            }
        )
        fig_season.add_hline(y=50, line_dash="dash", line_color="#555555")
        fig_season.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_season.update_xaxes(dtick=1)
        fig_season.update_yaxes(range=[0, 82])
        fig_season.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_season, use_container_width=True)

    st.divider()
    st.subheader("2. Tra cứu chuỗi thời gian theo từng tựa game cụ thể")
    top_games_order = df.groupby("gamename")["peak"].max().sort_values(ascending=False).index.tolist()
    selected_game = st.selectbox("Chọn hoặc gõ tên tựa game để khảo sát lịch sử:", top_games_order, index=0)

    gdf = df[df["gamename"] == selected_game].sort_values("date")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số tháng hoạt động", f"{len(gdf)} tháng")
    m2.metric("Đỉnh lịch sử (Max Peak)", f"{gdf['peak'].max():,}")
    m3.metric("Trung bình giai đoạn (Mean Avg)", f"{gdf['avg'].mean():,.1f}")
    m4.metric("Độ ổn định TB (Avg/Peak)", f"{gdf['avg_peak_perc_num'].mean():.1f}%")

    fig_game = go.Figure()
    fig_game.add_trace(go.Scatter(x=gdf["date"], y=gdf["avg"], mode="lines", name="Người chơi TB (avg)", line=dict(color="#2B5C8F", width=2.2)))
    fig_game.add_trace(go.Scatter(x=gdf["date"], y=gdf["peak"], mode="lines", name="Đỉnh điểm (peak)", line=dict(color="#E69F00", width=1.6, dash="dot")))
    fig_game.update_layout(
        title=f"Diễn biến lượng người chơi theo tháng: {selected_game}",
        xaxis_title="Thời gian", yaxis_title="Số người chơi đồng thời",
        hovermode="x unified", height=380, margin=dict(l=10, r=10, t=45, b=10)
    )
    st.plotly_chart(fig_game, use_container_width=True)

    fig09 = FIG_DIR / "fig09_lifecycle_stability.png"
    fig03 = FIG_DIR / "fig03_correlation_top10.png"
    c_img1, c_img2 = st.columns(2)
    if fig03.exists():
        with c_img1:
            st.markdown("**Ma trận tương quan & Top 10 Peak**")
            st.image(str(fig03), use_container_width=True)
    if fig09.exists():
        with c_img2:
            st.markdown("**Vòng đời 18 tháng đầu & Độ ổn định theo năm**")
            st.image(str(fig09), use_container_width=True)

# ------------------------------------------
# TAB 3: ĐÁNH GIÁ MÔ HÌNH & DATA DRIFT
# ------------------------------------------
with tab3:
    st.subheader("1. So sánh hiệu năng 6 mô hình (Tiền COVID 2019 vs COVID 2020–2021)")
    if "compare" in tables:
        st.dataframe(tables["compare"], use_container_width=True, hide_index=True)

    fig05 = FIG_DIR / "fig05_model_comparison_cm.png"
    if fig05.exists():
        st.image(str(fig05), use_container_width=True)

    st.subheader("2. Phân tích hiện tượng trượt phân phối (Data Drift) theo từng tháng")
    st.info(
        "Trước dịch (01/2020), XGBoost đạt Accuracy **60,2%**. Đúng 2 tháng bùng phát giãn cách xã hội "
        "(02/2020 → dự báo 03/2020 và 03/2020 → dự báo 04/2020), hiệu năng tụt xuống **23,9% – 25,5%** do phá vỡ "
        "quy luật mùa vụ truyền thống, sau đó hồi phục mạnh lên **53,6% – 69,5%** ở nửa cuối năm 2020."
    )
    fig06 = FIG_DIR / "fig06_monthly_data_drift.png"
    if fig06.exists():
        st.image(str(fig06), use_container_width=True)

    st.subheader("3. Giải thích mô hình bằng SHAP & Feature Importance")
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        fig08 = FIG_DIR / "fig08_shap_importance.png"
        if fig08.exists():
            st.image(str(fig08), use_container_width=True)
    with col_s2:
        if "shap" in tables:
            st.markdown("**Top 15 đặc trưng theo Mean(|SHAP|)**")
            st.dataframe(tables["shap"], use_container_width=True, hide_index=True)

# ------------------------------------------
# TAB 4: DEMO DỰ BÁO TRỰC TIẾP & GIẢ LẬP WHAT-IF
# ------------------------------------------
with tab4:
    st.subheader(f"Dự báo trạng thái biến động tháng kế tiếp bằng mô hình {BEST_MODEL_NAME}")
    df_infer = build_inference_features(df, FEATURES)
    latest_df = df_infer.sort_values("date").groupby("gamename").tail(1).copy()
    valid_games = latest_df.sort_values("avg", ascending=False)["gamename"].tolist()

    col_left, col_right = st.columns([1.1, 1.4])
    with col_left:
        demo_game = st.selectbox("Chọn tựa game cần dự báo:", valid_games, index=0)
        row = latest_df[latest_df["gamename"] == demo_game].iloc[0].copy()

        st.markdown(f"**Tháng dữ liệu mới nhất:** `{row['date'].strftime('%m/%Y')}`")
        st.markdown(f"- Lượng người chơi TB (`avg`): **{row['avg']:,.1f}**")
        st.markdown(f"- Đỉnh điểm (`peak`): **{int(row['peak']):,}** (Độ ổn định: **{row['avg_peak_perc_num']:.1f}%**)")
        st.markdown(f"- Biến động tháng hiện tại: **{row['pct_change_t']:+.1f}%**")
        st.markdown(f"- Động lượng 6 tháng (`momentum_6m`): **{row['momentum_6m']:+.3f}**")

        st.divider()
        st.markdown("**🎛️ Giả lập kịch bản tháng mục tiêu (What-If Analysis)**")
        default_next_m = int(row["next_month_num"])
        sim_month = st.selectbox(
            "Chọn tháng kế tiếp giả lập để xem tác động mùa vụ Steam Sale:",
            options=list(range(1, 13)),
            index=default_next_m - 1,
            format_func=lambda m: (
                f"Tháng {m} (Steam Sale / Nghỉ lễ)" if m in [1, 6, 7, 11, 12]
                else (f"Tháng {m} (Hậu khuyến mãi)" if m in [2, 8, 9] else f"Tháng {m} (Bình thường)")
            )
        )

    # Cập nhật vector đặc trưng theo tháng giả lập
    X_sample = pd.DataFrame([row[FEATURES]])
    X_sample["next_month_num"] = sim_month
    X_sample["next_month_sin"] = np.sin(2 * np.pi * sim_month / 12)
    X_sample["next_month_cos"] = np.cos(2 * np.pi * sim_month / 12)
    X_sample["is_major_sale_next"] = int(sim_month in [1, 6, 7, 11, 12])
    X_sample["is_post_sale_next"] = int(sim_month in [2, 8, 9])

    probs = model.predict_proba(X_sample)[0]
    pred_cls = int(np.argmax(probs))
    pred_label = CLASS_MAP[pred_cls]

    with col_right:
        if pred_cls == 0:
            st.error(f"### 📉 Dự báo cho Tháng {sim_month}: {pred_label} ({probs[0]*100:.1f}%)")
        elif pred_cls == 1:
            st.info(f"### ⚖️ Dự báo cho Tháng {sim_month}: {pred_label} ({probs[1]*100:.1f}%)")
        else:
            st.success(f"### 📈 Dự báo cho Tháng {sim_month}: {pred_label} ({probs[2]*100:.1f}%)")

        prob_df = pd.DataFrame({
            "Trạng thái": ["Suy giảm (< -10%)", "Ổn định (-10% đến +10%)", "Tăng trưởng (> +10%)"],
            "Xác suất (%)": [probs[0] * 100, probs[1] * 100, probs[2] * 100]
        })
        fig_prob = px.bar(
            prob_df, x="Trạng thái", y="Xác suất (%)", text="Xác suất (%)",
            color="Trạng thái",
            color_discrete_map={
                "Suy giảm (< -10%)": "#D95F69",
                "Ổn định (-10% đến +10%)": "#6C8EAD",
                "Tăng trưởng (> +10%)": "#4C9F70"
            },
            title="Phân bố xác suất dự báo 3 trạng thái biến động"
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_yaxes(range=[0, 100])
        fig_prob.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_prob, use_container_width=True)

    # Hiển thị lịch sử 12 tháng gần nhất của game đang chọn
    recent_hist = df[df["gamename"] == demo_game].sort_values("date").tail(12)
    fig_rec = px.line(
        recent_hist, x="date", y="avg", markers=True,
        title=f"Lịch sử 12 tháng gần nhất của {demo_game} (Cơ sở tính đặc trưng trễ & động lượng)",
        labels={"date": "Tháng", "avg": "Người chơi trung bình (avg)"}
    )
    fig_rec.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_rec, use_container_width=True)