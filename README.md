# 🎮 Phân tích dữ liệu và Phân loại trạng thái biến động lượng người chơi Steam (2012–2021)

Đề tài môn **Chuyên đề Tốt nghiệp Khoa học Dữ liệu 1 (KHDL 1)** — Khoa Công nghệ Thông tin, Trường Đại học Nguyễn Tất Thành.

Dự án tập trung xây dựng quy trình **tiền xử lý dữ liệu chuỗi thời gian**, **phân tích dữ liệu khám phá (EDA)** và **mô hình Học máy phân loại 3 lớp** nhằm dự báo sớm trạng thái biến động lượng người chơi tháng kế tiếp ($t \rightarrow t+1$) của các tựa game trên nền tảng Steam, đi kèm ứng dụng trực quan hóa tương tác bằng **Streamlit**.

---

## 1. Tổng quan bài toán & Tập dữ liệu

* **Dữ liệu gốc:** `6_NguoiChoi_Steam_2012-2021.csv` — gồm **83.631 bản ghi** × **7 thuộc tính** (`gamename`, `year`, `month`, `avg`, `gain`, `peak`, `avg_peak_perc`), bao phủ **1.258 tựa game** từ **07/2012 đến 02/2021**.
* **Bài toán phân loại 3 lớp (tháng kế tiếp $t+1$):** Dựa trên tỷ lệ phần trăm biến động $\Delta\%_{t+1} = \frac{\text{gain}_{t+1}}{\text{avg}_t} \times 100\%$:
  * **Lớp 0 — Suy giảm:** $\Delta\%_{t+1} < -10\%$
  * **Lớp 1 — Ổn định:** $-10\% \le \Delta\%_{t+1} \le +10\%$
  * **Lớp 2 — Tăng trưởng:** $\Delta\%_{t+1} > +10\%$
* **Tập dữ liệu mô hình hợp lệ:** **78.351 mẫu** (sau khi lọc chặt đứt gãy chuỗi thời gian và đảm bảo đủ độ trễ 3 tháng), với 3 lớp cân bằng tự nhiên (**34,8%** Suy giảm – **35,8%** Ổn định – **29,4%** Tăng trưởng).

---

## 2. Quy trình Xử lý dữ liệu & Khai phá đặc trưng

1. **Làm sạch & kiểm soát chất lượng dữ liệu:**
   * Loại bỏ ký tự điều khiển lỗi mã hóa (`\x99`...) trên **63 tựa game**.
   * Chuẩn hóa cột thời gian `date` (`datetime`) và sắp xếp theo từng tựa game.
   * Chuyển `avg_peak_perc` từ chuỗi `%` sang số thực, xử lý **156 dòng `"NaN%"`** (khi `peak = 0`) về `0.0`.
   * Kiểm soát **99 vị trí đứt gãy chuỗi thời gian** trên **74 tựa game** bằng điều kiện liên tiếp chặt `month_diff == 1`.
   * Biến đổi `log1p(avg)` giúp giảm độ lệch phân phối từ **Skew = 25,35** xuống **0,17** mà không xóa mất các tựa game top.
2. **Khai phá 27 đặc trưng chuỗi thời gian (chống Data Leakage):**
   * Nhóm quy mô & biến động tháng hiện tại (`log_avg`, `avg_peak_perc_num`, `peak_to_avg_ratio`, `pct_change_t_clip`).
   * Nhóm độ trễ 1–3 tháng (`lag1` → `lag3`, `avg_peak_diff`).
   * Nhóm cửa sổ trượt & động lượng 3–6 tháng (`roll_mean`, `roll_std`, `roll_pct_std_6m`, `momentum_3m`, `momentum_6m`).
   * Nhóm hồ sơ vòng đời lũy kế theo từng game (`Expanding Window`: `months_since_launch`, `ratio_to_hist_peak`, `game_hist_stable_rate`, `game_hist_down_rate`, `game_hist_abs_pct`).
   * Nhóm mùa vụ chu kỳ & lịch Steam Sale (`next_month_sin`, `next_month_cos`, `is_major_sale_next`, `is_post_sale_next`).

---

## 3. Kết quả thực nghiệm chính

Sử dụng chiến lược **chia tập theo thời gian (Time-based Split)**: Tập huấn luyện **2012–2019** (62.902 mẫu — 80,3%), Tập kiểm thử **2020–2021** (15.449 mẫu — 19,7%), kết hợp kịch bản đối chứng tiền COVID-19 (**Val 2019**).

| Mô hình | Val 2019 Macro-F1 (%) | Test 2020–2021 Macro-F1 (%) |
| :--- | :---: | :---: |
| **XGBoost** *(Mô hình tốt nhất trên Test)* | **57,97%** | **51,55%** *(Acc: 52,97%)* |
| HistGradientBoosting | 57,47% | 51,44% |
| LightGBM | 57,84% | 51,33% |
| Random Forest | 58,60% | 50,22% |
| Logistic Regression | 54,71% | 49,26% |
| Majority Baseline | 18,10% | 18,10% |

* **Phân tích Data Drift (COVID-19):** Trước dịch (01/2020), XGBoost đạt **60,2%** Accuracy; đúng 2 tháng giãn cách xã hội (**02/2020** và **03/2020**) hiệu năng giảm xuống **23,9% – 25,5%**, sau đó hồi phục mạnh lên **53,6% – 69,5%** ở nửa cuối năm 2020.
* **Giải thích mô hình (SHAP):** Hai đặc trưng ảnh hưởng lớn nhất là `is_major_sale_next` (lịch Steam Sale tháng kế tiếp) và `momentum_6m` (động lượng 6 tháng), tiếp theo là `roll_pct_std_6m` và `avg_peak_perc_num`.

---

## 4. Cấu trúc dự án

```text
Steam_Classification_KHDL1/
├── data/
│   └── 6_NguoiChoi_Steam_2012-2021.csv   # Dữ liệu gốc
├── src/
│   ├── preprocess_eda.py                 # Làm sạch dữ liệu, thống kê & xuất biểu đồ EDA
│   ├── train_evaluate.py                 # Tạo 27 đặc trưng, huấn luyện 5 mô hình, SHAP & Data Drift
│   ├── main.py                           # Chạy toàn bộ pipeline
│   └── predict_demo.py                   # Demo dự báo nhanh qua Terminal
├── outputs/
│   ├── figures/                          # 9 biểu đồ 300 DPI phục vụ báo cáo
│   ├── tables/                           # 4 bảng CSV tổng hợp kết quả
│   ├── models/                           # Mô hình tối ưu (steam_best_classifier.pkl)
│   └── steam_cleaned.csv                 # Dữ liệu đã làm sạch
├── app.py                                # Ứng dụng Dashboard tương tác Streamlit
├── requirements.txt                      # Danh sách thư viện Python
└── README.md