from src.model_pipeline import train_and_save_model


def main() -> None:
    trained = train_and_save_model()
    print("Model trained and saved.")
    print(f"Validation MAE: {trained.val_mae:.3f}")
    if trained.cutoff_date:
        print(f"Time-based split cutoff date: {trained.cutoff_date}")


if __name__ == "__main__":
    main()
