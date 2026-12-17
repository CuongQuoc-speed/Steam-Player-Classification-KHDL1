from pathlib import Path
import joblib
import pandas as pd
from train_evaluate import build_features

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUT_DIR / "models" / "steam_best_classifier.pkl"
CLEAN_PATH = OUT_DIR / "steam_cleaned.csv"


def run_demo():
    if not MODEL_PATH.exists() or not CLEAN_PATH.exists():
        print("Vui lòng chạy 'python src/main.py' trước để tạo dữ liệu sạch và mô hình!")
        return

    artifact = joblib.load(MODEL_PATH)
    model = artifact['model']
    features = artifact['features']
    class_map = artifact['class_mapping']

    df_clean = pd.read_csv(CLEAN_PATH, parse_dates=['date'])
    df_feat = build_features(df_clean, require_target=False)

    # Lấy bản ghi mới nhất (02/2021) của từng game để dự báo cho tháng kế tiếp (03/2021)
    latest = df_feat.sort_values('date').groupby('gamename').tail(1).copy()

    sample_games = [
        "Counter-Strike: Global Offensive",
        "Dota 2",
        "PLAYERUNKNOWN'S BATTLEGROUNDS",
        "Apex Legends",
        "Grand Theft Auto V",
        "Rust",
        "Cyberpunk 2077"
    ]

    print(f"\n=== DEMO DỰ BÁO TRẠNG THÁI THÁNG KẾ TIẾP (MÔ HÌNH: {artifact['model_name']}) ===")
    sub = latest[latest['gamename'].isin(sample_games)].copy()
    if not sub.empty:
        probs = model.predict_proba(sub[features])
        preds = model.predict(sub[features])
        rows = []
        for idx, (_, r) in enumerate(sub.iterrows()):
            rows.append({
                'Tựa game': r['gamename'],
                'Tháng gốc': r['date'].strftime('%Y-%m'),
                'Avg hiện tại': f"{r['avg']:,.0f}",
                'Dự báo tháng sau': class_map[int(preds[idx])],
                'P(Suy giảm)': f"{probs[idx, 0]*100:.1f}%",
                'P(Ổn định)': f"{probs[idx, 1]*100:.1f}%",
                'P(Tăng trưởng)': f"{probs[idx, 2]*100:.1f}%"
            })
        print(pd.DataFrame(rows).to_string(index=False))

    # Cho phép tra cứu bất kỳ tựa game nào
    while True:
        kw = input("\nNhập từ khóa tên game muốn dự báo (hoặc gõ 'q' để thoát): ").strip()
        if kw.lower() in ('q', 'quit', 'exit', ''):
            break
        matched = latest[latest['gamename'].str.contains(kw, case=False, na=False)].head(5)
        if matched.empty:
            print("Không tìm thấy tựa game phù hợp trong tập hợp lệ (cần tối thiểu 4 tháng liên tiếp).")
            continue
        probs = model.predict_proba(matched[features])
        preds = model.predict(matched[features])
        for idx, (_, r) in enumerate(matched.iterrows()):
            print(
                f"  - {r['gamename']} ({r['date'].strftime('%Y-%m')}, avg={r['avg']:,.0f}) "
                f"=> {class_map[int(preds[idx])]} "
                f"[Giảm: {probs[idx,0]*100:.1f}% | Ổn định: {probs[idx,1]*100:.1f}% | Tăng: {probs[idx,2]*100:.1f}%]"
            )


if __name__ == "__main__":
    run_demo()