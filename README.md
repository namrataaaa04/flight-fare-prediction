# Flight Fare Prediction

A Machine Learning regression project (TCS-211) that predicts flight ticket fares (`Price_INR`) from airline, route endpoints, departure slot, duration, stops, and days before departure.

**Institution:** Uttaranchal Institute of Technology, Uttaranchal University, Dehradun  
**Programme:** B.Tech. CSE 6 — Group 19  
**Submitted by:** Namrata Khare (Roll No. 37) & Nawaneeth Jonnada (Roll No. 38)  
**Project Guide:** Mr. Maneesh Sharma

## Dataset & Preprocessing
- **Source:** `flight_fares_dataset.csv` (1,600 raw rows, 9 columns; 1,594 rows after `dropna()`).
- **Features:** `Airline`, `Source`, `Destination`, `Departure_Slot`, `Duration_Mins`, `Stops_Num` (mapped from `Total_Stops`: `non-stop` -> `0`, `1 stop` -> `1`, `2 stops` -> `2`), `Days_Before_Departure`.
- **Encoding:** One-hot encoding with `pd.get_dummies(..., drop_first=True)`.
- **Split:** 80:20 train-test split (`1,275` train / `319` test, `random_state=42`).

## Models & Results (Test Set: 319 records)
| Model | MAE (INR) | RMSE (INR) | R² |
|---|---|---|---|
| Linear Regression | ₹560.06 | ₹700.64 | 0.9164 |
| Decision Tree (`max_depth=10`) | ₹728.96 | ₹928.72 | 0.8531 |
| **Random Forest (`n_estimators=120`, `max_depth=14`)** | **₹545.68** | **₹690.89** | **0.9187** |

Random Forest achieved the lowest MAE and RMSE and the highest R² among the three models.

## Files
- `Flight_Fare_Prediction_Group19.ipynb` — Complete Jupyter Notebook with data loading, cleaning, encoding, training, evaluation, and Actual vs Predicted plot.

## Requirements
- Python 3
- Jupyter Notebook
- `pandas`, `numpy`, `matplotlib`, `scikit-learn`

## Limitations & Future Scope
- Trained on a static 1,600-row CSV dataset without live airline inventory, taxes, or seasonality.
- Future improvements include larger/recent datasets, time-based validation, cross-validated hyperparameter tuning, and a simple prediction UI.
