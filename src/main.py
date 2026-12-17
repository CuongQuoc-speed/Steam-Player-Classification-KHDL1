from preprocess_eda import run_preprocess_and_eda
from train_evaluate import run_train_and_evaluate


def main():
    df_clean = run_preprocess_and_eda()
    run_train_and_evaluate(df_clean)
    print("\n>>> HOÀN TẤT TOÀN BỘ PIPELINE XỬ LÝ, PHÂN TÍCH VÀ PHÂN LOẠI 3 LỚP!")


if __name__ == "__main__":
    main()