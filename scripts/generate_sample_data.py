from pathlib import Path
import numpy as np
import pandas as pd

def main():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=1200, freq="D")
    t = np.arange(len(dates))
    weekly = 18 * np.sin(2 * np.pi * t / 7)
    yearly = 35 * np.sin(2 * np.pi * t / 365.25)
    trend = 0.045 * t
    promotions = rng.binomial(1, 0.08, len(dates)) * 45
    noise = rng.normal(0, 12, len(dates))
    sales = np.maximum(5, 180 + trend + weekly + yearly + promotions + noise)
    out = pd.DataFrame({"date": dates, "sales": sales.round(2), "promo": promotions.astype(int)})
    path = Path("data/raw/sales.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Created {path} with {len(out)} synthetic daily rows.")

if __name__ == "__main__":
    main()
