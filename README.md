# E-Shop Clothing Price Predictor

This project is a professional-grade web application developed with the Django framework to predict e-shop clothing prices based on user session behavior. By integrating a Random Forest Regressor trained on a real-world e-commerce dataset, the system analyzes contextual variables such as product category, color preferences, and geographic location to estimate prices with an $R^2$ accuracy of 80.92%. The platform features a user-friendly dashboard with categorical mapping, replacing raw data IDs with human-readable names like "Trousers" or "Germany," while implementing robust data validation and scaling to ensure reliable, real-time predictions.

A professional Machine Learning web application built with **Django** and **Scikit-Learn**. This tool predicts the price of clothing items based on real-time user session behavior, such as browsing category, location, and color preferences.


# Future Work: Expanding the Intelligence Suite
The roadmap for this project involves transitioning from a single Regression model to a multi-disciplinary AI system:

### **1. Intent Classification (Predicting Category)**
Objective: Instead of predicting price, the model will use a Random Forest Classifier to predict which product category (e.g., Trousers, Skirts, or Sale) a user is most likely to visit next based on their entry behavior.

Business Value: This allows for "Predictive Personalization," where the website layout changes dynamically to show the user the department they are most interested in.

### **2. Customer Segmentation (Clustering)**
Objective: Utilize unsupervised learning algorithms like K-Means or DBSCAN to group users into distinct behavioral clusters.

Business Value: Identifies "personas" such as Bargain Hunters (who frequent the sale page) or High-Value Shoppers (who look at premium categories), allowing for targeted marketing campaigns.

### **3. Demand & Trend Forecasting (Time Series)**
Objective: Apply Prophet or ARIMA models to the month and day features to forecast site traffic and sales volume.

Business Value: Helps inventory managers prepare for seasonal spikes and ensures the most popular categories are well-stocked before a predicted trend occurs.

---

## Model Performance
The project utilizes a **Random Forest Regressor** which was selected after rigorous comparison with XGBoost and Linear Regression models.

| Metric | Training Set | Testing Set |
| :--- | :---: | :---: |
| **R-Squared ($R^2$)** | 0.8213 | **0.8092** |
| **Mean Absolute Error (MAE)** | 2.0705 | **$2.14** |
| **Root Mean Squared Error (RMSE)** | 5.3027 | 5.4812 |

**Key Insight:** The model explains **80.92%** of the price variance using only contextual session data, demonstrating high reliability for e-commerce environments.

---

## Tech Stack
- **Backend:** Django 4.x
- **Machine Learning:** Scikit-Learn, Pandas, NumPy
- **Frontend:** HTML5, Bootstrap 5 (Responsive UI)
- **Serialization:** Joblib (for model/scaler persistence)

## 📂 Project Structure
```text
eshop_project/
├── core/               # Django project settings
├── predictor/          # Prediction logic and UI
│   ├── models/         # Contains .pkl model and scaler files
│   ├── templates/      # HTML dashboards
│   └── views.py        # ML inference logic & categorical mapping
├── manage.py           # Django CLI
└── requirements.txt    # Project dependencies
