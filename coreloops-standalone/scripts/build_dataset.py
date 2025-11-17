from src.data_pipeline import build_and_save_daily_customer_metrics


def main() -> None:
    path = build_and_save_daily_customer_metrics()
    print(f"Saved daily customer metrics to {path}")


if __name__ == "__main__":
    main()
