import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def generate_inventory_data():
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=365, freq="D")

    # Generate synthetic daily demand with trend and seasonality
    base_demand = 100
    seasonality = 20 * np.sin(np.linspace(0, 3.14 * 4, 365))
    noise = np.random.normal(0, 10, 365)
    demand = np.maximum(50, base_demand + seasonality + noise)

    df = pd.DataFrame({"date": dates, "demand": demand})
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["lag_1"] = df["demand"].shift(1)
    df["lag_7"] = df["demand"].shift(7)
    df["rolling_mean_7"] = df["demand"].shift(1).rolling(window=7).mean()

    return df.dropna()


def main():
    print("Generating warehouse shipment dataset...")
    df = generate_inventory_data()

    X = df[["day_of_week", "month", "lag_1", "lag_7", "rolling_mean_7"]]
    y = df["demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    print("Training demand forecasting model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    # Calculate Safety Stock (Lead Time = 3 days, Service Level Z = 1.65 for 95%)
    errors = y_test - predictions
    sigma_d = np.std(errors)
    lead_time = 3
    z_score = 1.65
    safety_stock = int(z_score * np.sqrt(lead_time) * sigma_d)

    print("\n--- Model Performance ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f} units")
    print(f"R2 Score: {r2:.2f}")

    print("\n--- Inventory Strategy ---")
    print(
        f"Recommended Safety Stock Level: {safety_stock} units (3-day lead time @ 95% service level)"
    )


if __name__ == "__main__":
    main()