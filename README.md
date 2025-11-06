# NYC Taxi Data Analysis Projects

This repository contains two machine learning projects analyzing the 2017 NYC Yellow Taxi Trip dataset. The first project focuses on predicting fare amounts, and the second predicts driver tips.

## Projects

### 1. Fare Amount Prediction (Regression)

This project builds a multiple linear regression model to predict taxi fare amounts based on trip characteristics.

* **Notebook:** `fare_prediction.ipynb`
* **Goal:** Predict the `fare_amount` for a taxi ride.
* **Approach:**
    * Cleaned and processed the 2017 Yellow Taxi Trip data.
    * Engineered new features, as the actual trip distance and duration are unknown before a ride. Key features include `mean_distance` and `mean_duration` based on pickup/dropoff location pairs, and a `rush_hour` binary.
    * Trained a multiple linear regression model.
* **Results:** The final model achieved strong performance on the test set:
    * **R-squared (R²):** 0.873
    * **Mean Absolute Error (MAE):** $2.12
    * **Root Mean Squared Error (RMSE):** $3.72

<img width="690" height="550" alt="image" src="https://github.com/user-attachments/assets/8d184023-93c7-4004-a031-14e90a71b2ee" />


### 2. Generous Tipper Classification

This project builds a classification model to identify "generous tippers" (those who tip 20% or more).

* **Notebook:** `generous_tipper_classifier.ipynb`
* **Goal:** Classify whether a ride will result in a "generous tip" (>= 20%).
* **Approach:**
    * Created a binary target variable `generous_tipper`.
    * Trained and compared two models: Random Forest and XGBoost.
    * Performed hyperparameter tuning on the champion model (XGBoost) to optimize performance.
* **Results:** The XGBoost classifier was selected as the champion model, demonstrating strong predictive power in identifying which trip factors (like `total_amount`, `fare_amount`, and `trip_distance`) are most influential in predicting a generous tip.
    * **Precision:** 0.684403
    * **Recall:** 0.815806
    * **Accuracy:** 0.707173
    * **F1-score:** 0.745734

<img width="516" height="432" alt="image" src="https://github.com/user-attachments/assets/6f445ba5-ed1b-4077-a5b4-465c3fc61c76" />

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn (for Linear Regression, RandomForestClassifier, StandardScaler, train_test_split)
* XGBoost (for XGBClassifier)
* Matplotlib & Seaborn (for visualization)
* Jupyter Notebook
