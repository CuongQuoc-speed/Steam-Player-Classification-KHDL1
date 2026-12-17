from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# CẤU HÌNH TRANG & CSS THÍCH ỨNG CẢ DARK / LIGHT MODE
# ==========================================
st.set_page_config(
    page_title="Steam Player Analytics & 3-Class Classification",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0F2027 0%, #1E3A5F 55%, #2C5364 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.7rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-banner p {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin: 0;
    }
    .kpi-card {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 5px solid #3B82F6;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: inherit;
        opacity: 0.75;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.6rem;
        color: inherit;
        font-weight: 700;
        margin-top: 0.2rem;
        line-height: 1.25;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: inherit;
        opacity: 0.72;
        margin-top: 0.25rem;
    }
    .layer-box {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-top: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
        color: inherit;
        line-height: 1.6;
        font-size: 0.92rem;
    }
    .layer-title {
        font-weight: 700;
        color: inherit;
        font-size: 1rem;
        margin-bottom: 0.45rem;
    }
    .layer-box code {
        background: rgba(59, 130, 246, 0.20);
        color: inherit;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
        font-size: 0.86em;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MOD_DIR = OUT_DIR / "models"

CLEAN_PATH = OUT_DIR / "steam_cleaned.csv"
MODEL_READY_PATH = OUT_DIR / "steam_model_ready.csv"
MODEL_PATH = MOD_DIR / "steam_best_classifier.pkl"


def render_kpi(label: str, value: str, sub: str = "", border_color: str = "#3B82F6"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# TẢI DỮ LIỆU & MÔ HÌNH (CÓ CACHE)
# ==========================================
@st.cache_data
def load_clean_data():
    return pd.read_csv(CLEAN_PATH, parse_dates=["date"])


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
    d = df.sort_values(["gamename", "date"]).reset_index(drop=True).copy()
    g = d.groupby("gamename")

    def mdiff(d1, d2):
        return (d1.dt.year - d2.dt.year) * 12 + (d1.dt.month - d2.dt.month)

    d["diff_prev_1"] = mdiff(d["date"], g["date"].shift(1))
    d["diff_prev_2"] = mdiff(d["date"], g["date"].shift(2))
    d["diff_prev_3"] = mdiff(d["date"], g["date"].shift(3))

    d["log_avg"] = np.log1p(d["avg"])
    d["peak_to_avg_ratio"] = np.where(d["avg"] > 0, d["peak"] / d["avg"], 1.0)
    d["pct_change_t"] = np.where(g["avg"].shift(1) > 0, (d["gain"] / g["avg"].shift(1)) * 100.0, 0.0)
    d["pct_change_t_clip"] = d["pct_change_t"].clip(-100, 300)

    d["log_avg_lag1"] = g["log_avg"].shift(1)
    d["log_avg_lag2"] = g["log_avg"].shift(2)
    d["log_avg_lag3"] = g["log_avg"].shift(3)
    d["pct_change_lag1"] = g["pct_change_t_clip"].shift(1)
    d["pct_change_lag2"] = g["pct_change_t_clip"].shift(2)
    d["avg_peak_diff"] = d["avg_peak_perc_num"] - g["avg_peak_perc_num"].shift(1)

    d["roll_mean_3m"] = g["log_avg"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    d["roll_std_3m"] = g["log_avg"].transform(lambda s: s.rolling(3, min_periods=3).std())
    d["roll_mean_6m"] = g["log_avg"].transform(lambda s: s.rolling(6, min_periods=3).mean())
    d["roll_std_6m"] = g["log_avg"].transform(lambda s: s.rolling(6, min_periods=3).std())
    d["roll_pct_std_6m"] = g["pct_change_t_clip"].transform(lambda s: s.rolling(6, min_periods=3).std())
    d["momentum_3m"] = d["log_avg"] - d["roll_mean_3m"]
    d["momentum_6m"] = d["log_avg"] - d["roll_mean_6m"]

    d["is_stable_t"] = ((d["pct_change_t"] >= -10) & (d["pct_change_t"] <= 10)).astype(float)
    d["is_down_t"] = (d["pct_change_t"] < -10).astype(float)
    d["game_hist_stable_rate"] = g["is_stable_t"].transform(lambda s: s.expanding(min_periods=3).mean())
    d["game_hist_down_rate"] = g["is_down_t"].transform(lambda s: s.expanding(min_periods=3).mean())
    d["game_hist_abs_pct"] = g["pct_change_t_clip"].transform(lambda s: s.abs().expanding(min_periods=3).mean())
    d["months_since_launch"] = g.cumcount() + 1
    d["expanding_max_log_avg"] = g["log_avg"].cummax()
    d["ratio_to_hist_peak"] = d["log_avg"] / (d["expanding_max_log_avg"] + 1e-5)

    d["next_month_num"] = (d["month_num"] % 12) + 1
    d["next_month_sin"] = np.sin(2 * np.pi * d["next_month_num"] / 12)
    d["next_month_cos"] = np.cos(2 * np.pi * d["next_month_num"] / 12)
    d["is_major_sale_next"] = d["next_month_num"].isin([6, 7, 11, 12, 1]).astype(int)
    d["is_post_sale_next"] = d["next_month_num"].isin([2, 8, 9]).astype(int)

    valid_mask = (d["diff_prev_1"] == 1) & (d["diff_prev_2"] == 2) & (d["diff_prev_3"] == 3)
    return d[valid_mask].dropna(subset=feature_list).reset_index(drop=True)


if not CLEAN_PATH.exists() or not MODEL_PATH.exists():
    st.error("Chưa tìm thấy dữ liệu sạch hoặc file mô hình trong outputs/. Hãy chạy python src/main.py trước.")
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
st.sidebar.markdown("## 🎮 Steam Analytics KHDL 1")
st.sidebar.caption("Chuyên đề Tốt nghiệp Khoa học Dữ liệu 1")
st.sidebar.divider()
st.sidebar.markdown(
    f"- **Mô hình tối ưu:** `{BEST_MODEL_NAME}`\n"
    f"- **Đặc trưng:** `{len(FEATURES)}` biến chuỗi thời gian\n"
    f"- **Tập Train:** `2012–2019` (62.902 mẫu)\n"
    f"- **Tập Test:** `2020–2021` (15.449 mẫu)"
)
st.sidebar.divider()
st.sidebar.markdown("**Quy ước nhãn 3 lớp ($t \\rightarrow t+1$):**")
st.sidebar.markdown(
    "- 🔴 **Suy giảm:** `< -10%`\n"
    "- 🔵 **Ổn định:** `-10% đến +10%`\n"
    "- 🟢 **Tăng trưởng:** `> +10%`"
)
st.sidebar.divider()
st.sidebar.markdown("**Tải xuống dữ liệu đã xử lý:**")
st.sidebar.download_button(
    label="⬇️ Dữ liệu sạch Tầng 1 (EDA)",
    data=CLEAN_PATH.read_bytes(),
    file_name="steam_cleaned.csv",
    mime="text/csv",
    use_container_width=True
)
if MODEL_READY_PATH.exists():
    st.sidebar.download_button(
        label="⬇️ Dữ liệu sạch Tầng 2 (27 biến)",
        data=MODEL_READY_PATH.read_bytes(),
        file_name="steam_model_ready.csv",
        mime="text/csv",
        use_container_width=True
    )

# ==========================================
# BANNER HEADER & 4 TAB CHÍNH
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>🎮 Phân tích dữ liệu & Phân loại trạng thái biến động người chơi Steam (2012–2021)</h1>
    <p>Hệ thống trực quan hóa quy trình Tiền xử lý chuỗi thời gian, Khám phá dữ liệu (EDA), Phân tích Data Drift và Dự báo phân loại 3 lớp bằng Học máy</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🧹 1. Tổng quan & Tiền xử lý",
    "📊 2. Phân tích khám phá (EDA)",
    "🤖 3. Mô hình, Data Drift & SHAP",
    "🔮 4. Demo Dự báo & Giả lập"
])

# ------------------------------------------
# TAB 1: TỔNG QUAN & TIỀN XỬ LÝ
# ------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Tổng bản ghi gốc", f"{len(df):,}", "07/2012 – 02/2021 (104 tháng)", "#3B82F6")
    with c2:
        render_kpi("Số tựa game duy nhất", f"{df['gamename'].nunique():,}", "0 dòng trùng lặp, 0 lỗi logic", "#10B981")
    with c3:
        render_kpi("Mẫu mô hình hợp lệ", "78,351", "Đã lọc 99 vị trí đứt gãy chuỗi", "#F59E0B")
    with c4:
        render_kpi("Mô hình dẫn đầu", BEST_MODEL_NAME, "Macro-F1: 51.55% (Test) | 57.97% (2019)", "#EF4444")

    st.markdown("### Kiến trúc 3 tầng xử lý dữ liệu chuỗi thời gian")
    l1, l2, l3 = st.columns(3)
    with l1:
        st.markdown("""
        <div class="layer-box" style="border-top-color:#3B82F6;">
            <div class="layer-title">Tầng 1 — Làm sạch kỹ thuật (83.631 dòng)</div>
            Loại ký tự điều khiển <code>\\x99</code> (63 game), chuẩn hóa <code>datetime</code>, chuyển <code>avg_peak_perc</code> sang số thực và xử lý 156 dòng <code>NaN%</code> khi <code>peak = 0</code>.
        </div>
        """, unsafe_allow_html=True)
    with l2:
        st.markdown("""
        <div class="layer-box" style="border-top-color:#F59E0B;">
            <div class="layer-title">Tầng 2 — Lọc đứt gãy & 27 đặc trưng (78.351 mẫu)</div>
            Kiểm soát chặt <code>month_diff == 1</code>, biến đổi <code>log1p(avg)</code> giảm Skew từ 25,35 về 0,17, tạo đặc trưng Lag, Rolling, Expanding & Mùa vụ chống rò rỉ dữ liệu.
        </div>
        """, unsafe_allow_html=True)
    with l3:
        st.markdown("""
        <div class="layer-box" style="border-top-color:#10B981;">
            <div class="layer-title">Tầng 3 — Chia tập thời gian & Chuẩn hóa</div>
            Chia Time-based Split: Train 2012–2019 (62.902 mẫu — 80,3%) và Test 2020–2021 (15.449 mẫu — 19,7%); gắn <code>StandardScaler</code> trong <code>Pipeline</code> cho mô hình tuyến tính.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Tóm tắt 6 vấn đề chất lượng dữ liệu đã kiểm soát")
    qa_df = pd.DataFrame([
        ["Khuyết giá trị ở cột gain", "1.258 dòng NaN (100% ở tháng đầu tiên của mỗi game)", "Giữ nguyên cho EDA; tự lọc khi tính độ trễ 3 tháng"],
        ["Sai kiểu & 'NaN%' ở avg_peak_perc", "Chuỗi dính ký tự %, 156 dòng 'NaN%' tại peak = 0", "Bỏ ký tự %, ép kiểu float, điền 0.0 cho dòng peak = 0"],
        ["Lỗi mã hóa tên game", "63 tựa game dính ký tự điều khiển (\\x99, VD: HITMAN 2)", "Chuẩn hóa chuỗi bằng biểu thức chính quy (Regex)"],
        ["Đứt gãy chuỗi thời gian", "74 tựa game bị khuyết tháng giữa chừng (99 vị trí)", "Lọc chặt điều kiện tháng liên tiếp (month_diff == 1)"],
        ["Phân phối siêu lệch & Ngoại lai", "Biến avg có Skew = 25,35; 13,4% ngoại lai theo IQR", "Giữ game top, biến đổi log1p(avg) đưa Skew về 0,17"],
        ["Đa cộng tuyến rất cao", "Tương quan Pearson giữa avg và peak đạt r = 0,988", "Dùng log1p(avg) kết hợp tỷ số avg_peak_perc và peak/avg"]
    ], columns=["Vấn đề phát hiện", "Thực trạng đo được", "Giải pháp tiền xử lý"])
    st.dataframe(qa_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Hồ sơ dữ liệu gốc (01_data_profile.csv)**")
        if "profile" in tables:
            st.dataframe(tables["profile"], use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Thống kê mô tả các biến số (02_descriptive_stats.csv)**")
        if "desc" in tables:
            st.dataframe(tables["desc"], use_container_width=True, hide_index=True)

    fig02 = FIG_DIR / "fig02_log_transform.png"
    if fig02.exists():
        st.markdown("### Hiệu quả biến đổi log1p(avg) giảm độ lệch phân phối")
        st.image(str(fig02), use_container_width=True)

# ------------------------------------------
# TAB 2: PHÂN TÍCH KHÁM PHÁ (EDA) TƯƠNG TÁC
# ------------------------------------------
with tab2:
    st.markdown("### 1. Xu hướng tăng trưởng hệ sinh thái & Tính mùa vụ Steam Sale")
    yr_range = st.slider("Lọc khoảng thời gian khảo sát:", 2012, 2021, (2012, 2021))
    df_f = df[(df["year"] >= yr_range[0]) & (df["year"] <= yr_range[1])]

    col1, col2 = st.columns(2)
    with col1:
        monthly_sum = df_f.groupby("date", as_index=False)["avg"].sum()
        monthly_sum["avg_M"] = monthly_sum["avg"] / 1e6
        fig_trend = px.area(
            monthly_sum, x="date", y="avg_M",
            title="Tổng lượng người chơi đồng thời trung bình theo tháng (Triệu)",
            labels={"date": "Thời gian", "avg_M": "Người chơi (Triệu)"},
            color_discrete_sequence=["#3B82F6"]
        )
        fig_trend.update_layout(height=395, margin=dict(l=10, r=10, t=45, b=10), hovermode="x unified")
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        season = df_f.dropna(subset=["gain"]).groupby("month_num", as_index=False).agg(
            pct_grow=("gain", lambda s: round((s > 0).mean() * 100, 1))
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
                "Tháng Sale / Nghỉ lễ (Tăng mạnh)": "#10B981",
                "Tháng hậu Sale (Suy giảm)": "#EF4444",
                "Trung tính": "#64748B"
            }
        )
        fig_season.add_hline(y=50, line_dash="dash", line_color="#94A3B8")
        fig_season.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_season.update_xaxes(dtick=1)
        fig_season.update_yaxes(range=[0, 82])
        fig_season.update_layout(height=395, margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_season, use_container_width=True)

    st.divider()
    st.markdown("### 2. Khảo sát chuỗi thời gian chi tiết theo từng tựa game")
    top_games_order = df.groupby("gamename")["peak"].max().sort_values(ascending=False).index.tolist()
    selected_game = st.selectbox("Chọn hoặc gõ tên tựa game:", top_games_order, index=0)

    gdf = df[df["gamename"] == selected_game].sort_values("date")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi("Số tháng hoạt động", f"{len(gdf)}", "Lịch sử ghi nhận trên Steam", "#3B82F6")
    with m2:
        render_kpi("Đỉnh lịch sử (Peak)", f"{gdf['peak'].max():,}", "Người chơi đồng thời cao nhất", "#F59E0B")
    with m3:
        render_kpi("Trung bình (Mean Avg)", f"{gdf['avg'].mean():,.1f}", "Người chơi đồng thời TB", "#10B981")
    with m4:
        render_kpi("Độ ổn định (Avg/Peak)", f"{gdf['avg_peak_perc_num'].mean():.1f}%", "Tỷ lệ duy trì trong ngày", "#94A3B8")

    fig_game = go.Figure()
    fig_game.add_trace(go.Scatter(
        x=gdf["date"], y=gdf["avg"], mode="lines", name="Trung bình (avg)",
        line=dict(color="#3B82F6", width=2.4), fill="tozeroy", fillcolor="rgba(59,130,246,0.12)"
    ))
    fig_game.add_trace(go.Scatter(
        x=gdf["date"], y=gdf["peak"], mode="lines", name="Đỉnh điểm (peak)",
        line=dict(color="#F59E0B", width=1.7, dash="dot")
    ))
    fig_game.update_layout(
        title=f"Diễn biến lượng người chơi theo tháng: {selected_game}",
        xaxis_title="Thời gian", yaxis_title="Số người chơi đồng thời",
        hovermode="x unified", height=380, margin=dict(l=10, r=10, t=45, b=10)
    )
    st.plotly_chart(fig_game, use_container_width=True)

    c_img1, c_img2 = st.columns(2)
    fig03 = FIG_DIR / "fig03_correlation_top10.png"
    fig09 = FIG_DIR / "fig09_lifecycle_stability.png"
    if fig03.exists():
        with c_img1:
            st.markdown("**Ma trận tương quan Pearson & Top 10 tựa game đỉnh điểm**")
            st.image(str(fig03), use_container_width=True)
    if fig09.exists():
        with c_img2:
            st.markdown("**Vòng đời người chơi 18 tháng đầu & Độ ổn định theo năm**")
            st.image(str(fig09), use_container_width=True)

# ------------------------------------------
# TAB 3: ĐÁNH GIÁ MÔ HÌNH, DATA DRIFT & SHAP
# ------------------------------------------
with tab3:
    st.markdown("### 1. Bảng so sánh hiệu năng 6 mô hình phân loại 3 lớp")
    if "compare" in tables:
        st.dataframe(tables["compare"], use_container_width=True, hide_index=True)

    fig05 = FIG_DIR / "fig05_model_comparison_cm.png"
    if fig05.exists():
        st.image(str(fig05), use_container_width=True)

    st.markdown("### 2. Phân tích hiện tượng trượt phân phối (Data Drift) giai đoạn COVID-19")
    st.info(
        "**Phát hiện trọng tâm:** Trước dịch (01/2020), **XGBoost** đạt Accuracy **60,2%**. Đúng 2 tháng giãn cách xã hội "
        "(02/2020 → dự báo 03/2020 và 03/2020 → dự báo 04/2020), hiệu năng giảm sâu xuống **23,9% – 25,5%** do cú sốc ngoại sinh "
        "phá vỡ quy luật mùa vụ truyền thống, sau đó hồi phục mạnh về **53,6% – 69,5%** ở nửa cuối năm 2020."
    )
    fig06 = FIG_DIR / "fig06_monthly_data_drift.png"
    if fig06.exists():
        st.image(str(fig06), use_container_width=True)

    st.markdown("### 3. Giải thích mô hình bằng SHAP (Mean |SHAP value|)")
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        fig08 = FIG_DIR / "fig08_shap_importance.png"
        if fig08.exists():
            st.image(str(fig08), use_container_width=True)
    with col_s2:
        if "shap" in tables:
            st.markdown("**Top 15 đặc trưng ảnh hưởng mạnh nhất**")
            st.dataframe(tables["shap"], use_container_width=True, hide_index=True)

# ------------------------------------------
# TAB 4: DEMO DỰ BÁO TRỰC TIẾP & GIẢ LẬP WHAT-IF
# ------------------------------------------
with tab4:
    st.markdown(f"### Dự báo trạng thái biến động tháng kế tiếp bằng mô hình `{BEST_MODEL_NAME}`")
    df_infer = build_inference_features(df, FEATURES)
    latest_df = df_infer.sort_values("date").groupby("gamename").tail(1).copy()
    valid_games = latest_df.sort_values("avg", ascending=False)["gamename"].tolist()

    col_left, col_right = st.columns([1.05, 1.45])
    with col_left:
        demo_game = st.selectbox("Chọn tựa game cần dự báo:", valid_games, index=0)
        row = latest_df[latest_df["gamename"] == demo_game].iloc[0].copy()

        st.markdown(f"**Hồ sơ tại tháng mới nhất (`{row['date'].strftime('%m/%Y')}`):**")
        st.markdown(
            f"- Lượng người chơi TB (`avg`): **{row['avg']:,.1f}**\n"
            f"- Đỉnh điểm (`peak`): **{int(row['peak']):,}** (Ổn định: **{row['avg_peak_perc_num']:.1f}%**)\n"
            f"- Biến động tháng hiện tại: **{row['pct_change_t']:+.1f}%**\n"
            f"- Động lượng 6 tháng (`momentum_6m`): **{row['momentum_6m']:+.3f}**\n"
            f"- Tuổi đời trên Steam: **{int(row['months_since_launch'])} tháng**"
        )

        st.divider()
        st.markdown("**🎛️ Giả lập kịch bản mùa vụ (What-If Analysis)**")
        default_next_m = int(row["next_month_num"])
        sim_month = st.selectbox(
            "Đổi tháng mục tiêu kế tiếp để quan sát tác động Steam Sale:",
            options=list(range(1, 13)),
            index=default_next_m - 1,
            format_func=lambda m: (
                f"Tháng {m} — Mùa Steam Sale / Nghỉ lễ" if m in [1, 6, 7, 11, 12]
                else (f"Tháng {m} — Giai đoạn hậu khuyến mãi" if m in [2, 8, 9] else f"Tháng {m} — Tháng bình thường")
            )
        )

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
            st.error(f"### 📉 Dự báo Tháng {sim_month}: {pred_label} — Xác suất {probs[0]*100:.1f}%")
        elif pred_cls == 1:
            st.info(f"### ⚖️ Dự báo Tháng {sim_month}: {pred_label} — Xác suất {probs[1]*100:.1f}%")
        else:
            st.success(f"### 📈 Dự báo Tháng {sim_month}: {pred_label} — Xác suất {probs[2]*100:.1f}%")

        prob_df = pd.DataFrame({
            "Trạng thái": [CLASS_MAP[0], CLASS_MAP[1], CLASS_MAP[2]],
            "Xác suất (%)": [probs[0] * 100, probs[1] * 100, probs[2] * 100]
        })
        fig_prob = px.bar(
            prob_df, x="Trạng thái", y="Xác suất (%)", text="Xác suất (%)",
            color="Trạng thái",
            color_discrete_map={
                CLASS_MAP[0]: "#EF4444",
                CLASS_MAP[1]: "#64748B",
                CLASS_MAP[2]: "#10B981"
            },
            title="Phân bố xác suất dự báo 3 trạng thái biến động"
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_yaxes(range=[0, 105])
        fig_prob.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_prob, use_container_width=True)

    recent_hist = df[df["gamename"] == demo_game].sort_values("date").tail(12)
    fig_rec = px.line(
        recent_hist, x="date", y="avg", markers=True,
        title=f"Lịch sử 12 tháng gần nhất của {demo_game} (Cơ sở tính đặc trưng trễ & động lượng)",
        labels={"date": "Tháng", "avg": "Người chơi trung bình (avg)"},
        color_discrete_sequence=["#3B82F6"]
    )
    fig_rec.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    st.plotly_chart(fig_rec, use_container_width=True)