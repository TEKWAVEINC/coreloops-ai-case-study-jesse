import argparse
from datetime import datetime

import pandas as pd

from src import config
from src.model_pipeline import build_features_for_prediction, load_trained_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Predict next-day net_gbp per customer.\n"
            "The provided --date is the last date with observed metrics; "
            "the prediction is for the following calendar day."
        )
    )
    parser.add_argument("--customer", required=True, help="Customer ID, e.g. C00042")
    parser.add_argument(
        "--date",
        required=True,
        help="Last observed date (YYYY-MM-DD). Prediction is for date + 1 day.",
    )

    args = parser.parse_args()
    customer_id = args.customer
    as_of_date = datetime.strptime(args.date, "%Y-%m-%d").date()

    metrics = pd.read_csv(config.METRICS_PATH, parse_dates=["date"])
    model_info = load_trained_model()

    try:
        X, prediction_date = build_features_for_prediction(
            metrics=metrics,
            customer_id=customer_id,
            as_of_date=as_of_date,
            feature_columns=model_info.feature_columns,
        )
        y_hat = float(model_info.model.predict(X)[0])
        print(
            f"Predicted net_gbp for customer {customer_id} "
            f"on {prediction_date.isoformat()} is {y_hat:.2f} GBP"
        )
    except ValueError as exc:
        print(str(exc))
        print(
            f"Falling back to baseline mean: "
            f"{model_info.baseline_mean:.2f} GBP"
        )


if __name__ == "__main__":
    main()
