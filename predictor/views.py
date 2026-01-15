from django.shortcuts import render
import joblib
import numpy as np
import pandas as pd
import os

# Get the path to your models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(
    BASE_DIR, "predictor", "models", "e_shop_clothing_rf_best.pkl"
)
SCALER_PATH = os.path.join(BASE_DIR, "predictor", "models", "e_shop_scaler.pkl")

# Load once when server starts
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
COUNTRY_MAP = {
    1: "Australia",
    2: "Austria",
    3: "Belgium",
    4: "British Virgin Islands",
    5: "Cayman Islands",
    6: "Christmas Island",
    7: "Croatia",
    8: "Cyprus",
    9: "Czech Republic",
    10: "Denmark",
    11: "Estonia",
    12: "unidentified",
    13: "Faroe Islands",
    14: "Finland",
    15: "France",
    16: "Germany",
    17: "Greece",
    18: "Hungary",
    19: "Iceland",
    20: "India",
    21: "Ireland",
    22: "Italy",
    23: "Latvia",
    24: "Lithuania",
    25: "Luxembourg",
    26: "Mexico",
    27: "Netherlands",
    28: "Norway",
    29: "Poland",
    30: "Portugal",
    31: "Romania",
    32: "Russia",
    33: "San Marino",
    34: "Slovakia",
    35: "Slovenia",
    36: "Spain",
    37: "Sweden",
    38: "Switzerland",
    39: "Ukraine",
    40: "United Arab Emirates",
    41: "United Kingdom",
    42: "USA",
    43: "biz (*.biz)",
    44: "com (*.com)",
    45: "int (*.int)",
    46: "net (*.net)",
    47: "org (*.org)",
}
CATEGORY_MAP = {1: "trousers", 2: "skirts", 3: "blouses", 4: "sale"}
COLOUR_MAP = {
    1: "beige",
    2: "black",
    3: "blue",
    4: "brown",
    5: "burgundy",
    6: "gray",
    7: "green",
    8: "navy blue",
    9: "of many colors",
    10: "olive",
    11: "pink",
    12: "red",
    13: "violet",
    14: "white",
}
PHOTO_MAP = {1: "en face", 2: "profile"}
LOCATION_MAP = {
    1: "top left",
    2: "top in the middle",
    3: "top right",
    4: "bottom left",
    5: "bottom in the middle",
    6: "bottom right",
}


def index(request):
    # Pass these maps to the frontend
    context = {
        "categories": CATEGORY_MAP,
        "countries": COUNTRY_MAP,
        "colours": COLOUR_MAP,
        "locations": LOCATION_MAP,
        "photos": PHOTO_MAP,
    }

    # ... inside your index function ...

    if request.method == "POST":
        try:
            # 1. Collect inputs as a list first
            raw_data = [
                max(1, float(request.POST.get("month"))),
                max(1, float(request.POST.get("day"))),
                max(1, float(request.POST.get("order"))),
                float(request.POST.get("country")),
                float(request.POST.get("page1")),
                float(request.POST.get("colour")),
                float(request.POST.get("location")),
                float(request.POST.get("photography")),
                max(1, float(request.POST.get("page"))),
            ]

            # 2. Convert to DataFrame with EXACT same column names used during training
            # Ensure these names match the columns in your X_train exactly!
            feature_names = [
                "month",
                "day",
                "order",
                "country",
                "page1_category",
                "colour",
                "location",
                "model_photography",
                "page",
            ]
            input_df = pd.DataFrame([raw_data], columns=feature_names)

            # 3. Scale using the DataFrame (Warning will disappear now)
            scaled_inputs = scaler.transform(input_df)

            # 4. Predict
            log_pred = model.predict(scaled_inputs)
            context["prediction"] = round(np.expm1(log_pred)[0], 2)

        except Exception as e:
            context["error"] = str(e)
    return render(request, "index.html", context)
