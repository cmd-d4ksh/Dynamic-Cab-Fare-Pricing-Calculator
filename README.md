# Dynamic Cab Fare Price Calculator

A machine learning-powered web application that predicts dynamic cab fares using a tuned Random Forest model. The app considers various factors like rider demand, driver availability, location, time of booking, and customer loyalty to estimate optimal pricing.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20App-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)

## Features

- **Dynamic Pricing Prediction**: Estimates cab fares based on real-time market conditions
- **Multiple Input Parameters**: 
  - Number of riders and drivers
  - Past ride history
  - Average ratings
  - Expected ride duration
  - Location category (Rural/Suburban/Urban)
  - Customer loyalty status (Regular/Silver/Gold)
  - Time of booking (Morning/Afternoon/Evening/Night)
  - Vehicle type (Economy/Premium)
- **Interactive UI**: User-friendly interface with sliders and dropdowns
- **Machine Learning Model**: Random Forest regressor trained on historical pricing data

## Project Structure

```
├── app.py                 # Flask web application
├── DPML.py               # Model training script
├── requirements.txt      # Python dependencies
├── data/
│   ├── dynamic_pricing.csv
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   └── y_test.csv
├── models/
│   ├── final_random_forest.pkl
│   └── scaler.pkl
├── static/
│   └── styles.css
└── templates/
    └── index.html
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone the Repository

```bash
git clone https://github.com/kshah00/Dynamic-Cab-Fare-Price-Calculator.git
cd Dynamic-Cab-Fare-Price-Calculator
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install flask pandas scikit-learn numpy matplotlib seaborn
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
pip install flask pandas  # Additional required packages
```

## Usage

### Running the Web Application

1. Start the Flask server:

```bash
python app.py
```

2. Open your browser and navigate to:

```
http://localhost:5001
```

3. Enter the ride parameters:
   - Adjust sliders for numerical inputs
   - Select dropdown options for categorical features
   - Click **Calculate Fare** to get the predicted price

### Training the Model (Optional)

If you want to retrain the model with new data:

```bash
python DPML.py
```

This will:
- Load and preprocess the training data
- Train a Random Forest model with hyperparameter tuning
- Save the model and scaler to the `models/` directory

## Model Details

The prediction model uses the following features:

| Feature | Description |
|---------|-------------|
| `number_of_riders` | Current number of ride requests |
| `number_of_drivers` | Available drivers in the area |
| `number_of_past_rides` | Customer's ride history count |
| `average_ratings` | Driver/customer rating (1-5) |
| `expected_ride_duration` | Estimated trip duration in minutes |
| `location_category` | Rural, Suburban, or Urban |
| `customer_loyalty_status` | Regular, Silver, or Gold |
| `time_of_booking` | Morning, Afternoon, Evening, or Night |
| `vehicle_type` | Economy or Premium |

### Engineered Features

- **Demand-Supply Ratio**: `number_of_riders / number_of_drivers`
- **Duration-Ratings Interaction**: `expected_ride_duration * average_ratings`

## API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Load the fare calculator form |
| POST | `/` | Submit parameters and get fare prediction |

## Technologies Used

- **Backend**: Flask (Python)
- **Machine Learning**: scikit-learn (Random Forest)
- **Data Processing**: pandas, NumPy
- **Visualization**: matplotlib, seaborn
- **Frontend**: HTML, CSS

## License

This project is open source and available under the [MIT License](LICENSE).

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
