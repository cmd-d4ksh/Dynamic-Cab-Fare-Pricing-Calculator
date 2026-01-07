from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model + scaler
model = pickle.load(open("models/final_random_forest.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# Final feature list (MUST MATCH DPML)
FEATURE_COLUMNS = [
    'number_of_riders','number_of_drivers','number_of_past_rides',
    'average_ratings','expected_ride_duration',
    'location_category_Suburban','location_category_Urban',
    'customer_loyalty_status_Regular','customer_loyalty_status_Silver',
    'time_of_booking_Evening','time_of_booking_Morning',
    'time_of_booking_Night','vehicle_type_Premium',
    'demand_supply_ratio','duration_ratings_interaction'
]

# Default form values
DEFAULTS = {
    'number_of_riders': 20,
    'number_of_drivers': 20,
    'number_of_past_rides': 10,
    'average_ratings': 4.0,
    'expected_ride_duration': 30,
    'location_category': 'Suburban',
    'customer_loyalty_status': 'Regular',
    'time_of_booking': 'Morning',
    'vehicle_type': 'Economy'
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    history = []
    form_data = DEFAULTS.copy()

    if request.method == "POST":
        form = request.form
        
        # Preserve form values
        form_data = {
            'number_of_riders': int(form["number_of_riders"]),
            'number_of_drivers': int(form["number_of_drivers"]),
            'number_of_past_rides': int(form["number_of_past_rides"]),
            'average_ratings': float(form["average_ratings"]),
            'expected_ride_duration': int(form["expected_ride_duration"]),
            'location_category': form["location_category"],
            'customer_loyalty_status': form["customer_loyalty_status"],
            'time_of_booking': form["time_of_booking"],
            'vehicle_type': form["vehicle_type"]
        }

        df = pd.DataFrame([{
            "number_of_riders": form_data["number_of_riders"],
            "number_of_drivers": form_data["number_of_drivers"],
            "number_of_past_rides": form_data["number_of_past_rides"],
            "average_ratings": form_data["average_ratings"],
            "expected_ride_duration": form_data["expected_ride_duration"],
            "location_category_Suburban": 1 if form_data["location_category"] == "Suburban" else 0,
            "location_category_Urban": 1 if form_data["location_category"] == "Urban" else 0,
            "customer_loyalty_status_Regular": 1 if form_data["customer_loyalty_status"] == "Regular" else 0,
            "customer_loyalty_status_Silver": 1 if form_data["customer_loyalty_status"] == "Silver" else 0,
            "time_of_booking_Evening": 1 if form_data["time_of_booking"] == "Evening" else 0,
            "time_of_booking_Morning": 1 if form_data["time_of_booking"] == "Morning" else 0,
            "time_of_booking_Night": 1 if form_data["time_of_booking"] == "Night" else 0,
            "vehicle_type_Premium": 1 if form_data["vehicle_type"] == "Premium" else 0
        }])

        # Scale numerical features
        num = ['number_of_riders','number_of_drivers','number_of_past_rides',
               'average_ratings','expected_ride_duration']
        df[num] = scaler.transform(df[num])

        # engineered
        df["demand_supply_ratio"] = df["number_of_riders"] / df["number_of_drivers"]
        df["duration_ratings_interaction"] = df["expected_ride_duration"] * df["average_ratings"]

        df = df[FEATURE_COLUMNS]

        pred = model.predict(df)[0]
        prediction = round(float(pred), 2)
        history.append(prediction)

    return render_template("index.html", prediction=prediction, history=history, form=form_data)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)