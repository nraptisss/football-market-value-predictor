# Football Player Market Value Predictor

A machine learning project that predicts football player market values using data from Transfermarkt. This tool helps scouts, analysts, and football enthusiasts estimate how much a player is worth based on their performance, age, position, and other factors.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Feature Engineering](#feature-engineering)
- [Model Performance](#model-performance)
- [Examples](#examples)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

This project uses machine learning to predict the market value of football players from the Top 5 European leagues:
- Premier League (England)
- La Liga (Spain)
- Bundesliga (Germany)
- Serie A (Italy)
- Ligue 1 (France)

The model analyzes various player attributes including:
- Age and physical attributes
- On-field performance statistics
- Injury history
- Transfer history
- National team performance

## Features

- **Data Processing Pipeline**: Automatically loads and processes 8 different data sources
- **Feature Engineering**: Creates 25+ meaningful features from raw data
- **Multiple ML Models**: Compares Linear Regression, Ridge, Random Forest, and Gradient Boosting
- **Model Evaluation**: Comprehensive metrics including MAE, RMSE, R², and MAPE
- **Saved Models**: Pre-trained models ready for prediction
- **Jupyter Notebook**: Interactive analysis and visualization

## Results

| Metric | Value |
|--------|-------|
| **Players Analyzed** | 20,957 |
| **Features Used** | 1,446 |
| **Best Model** | Random Forest |
| **Test MAE** | 0.37M EUR |
| **Test R²** | 0.9394 (93.94%) |
| **Test MAPE** | 27.6% |

The model can predict player market values with an average error of only **370,000 EUR**.

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/nraptisss/football-market-value-predictor.git
cd football-market-value-predictor
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete pipeline:

```bash
python test_pipeline.py
```

This will:
1. Load all data from the datalake
2. Filter for Top 5 European leagues
3. Create features
4. Train models
5. Save the best model to `models/random_forest.joblib`

### Using the Trained Model

```python
import joblib
import pandas as pd

# Load the saved model
model_data = joblib.load('models/random_forest.joblib')
model = model_data['model']
feature_cols = model_data['feature_cols']

# Prepare your data (must have same features as training)
# X_new = ... your feature matrix

# Make predictions
predictions = model.predict(X_new)
print(f"Predicted market value: {predictions[0]:.2f}M EUR")
```

### Jupyter Notebook

For interactive analysis:

```bash
jupyter notebook notebooks/01_market_value_prediction.ipynb
```

## Project Structure

```
football-market-value-predictor/
|
|-- datalake/                        # Raw data directory
|   |-- transfermarkt/
|       |-- player_profiles/         # Player information
|       |-- player_market_value/     # Historical market values
|       |-- player_performances/     # Match statistics
|       |-- player_injuries/         # Injury records
|       |-- transfer_history/        # Transfer records
|       |-- player_national_performances/  # International caps
|       |-- team_details/            # Team information
|       |-- team_competitions_seasons/     # Team season data
|
|-- src/                             # Source code
|   |-- __init__.py
|   |-- config.py                    # Configuration settings
|   |-- data/
|   |   |-- __init__.py
|   |   |-- loader.py                # Data loading utilities
|   |   |-- feature_engineer.py      # Feature creation
|   |
|   |-- models/
|       |-- __init__.py
|       |-- trainer.py               # Model training
|       |-- evaluator.py             # Evaluation & visualization
|
|-- notebooks/                       # Jupyter notebooks
|   |-- 01_market_value_prediction.ipynb
|
|-- models/                          # Saved models
|   |-- random_forest.joblib         # Trained model
|   |-- README.md
|
|-- plans/                           # Project planning
|   |-- market_value_predictor.md
|
|-- test_pipeline.py                 # Test script
|-- requirements.txt                 # Dependencies
|-- README.md                        # This file
|-- ELI5.md                          # Simple explanation
```

## How It Works

### 1. Data Loading

The pipeline loads 8 CSV files containing:
- **Player Profiles**: Name, age, height, position, foot, citizenship
- **Market Values**: Historical market value records over time
- **Performances**: Goals, assists, minutes, cards per season
- **Injuries**: Injury type, days missed, games missed
- **Transfers**: Transfer fees, clubs involved
- **National Performances**: International caps and goals
- **Team Details**: Club information
- **Team Competitions**: League standings and performance

### 2. Data Filtering

Only players from Top 5 European leagues are included:
- Premier League (England)
- La Liga (Spain)
- Bundesliga (Germany)
- Serie A (Italy)
- Ligue 1 (France)

### 3. Feature Engineering

Raw data is transformed into meaningful features:

| Category | Features Created |
|----------|-----------------|
| **Profile** | Age, height, position category, preferred foot, citizenship |
| **Performance** | Total goals/assists, per-90 metrics, recent form |
| **Market** | Current value, value trend, average change |
| **Injury** | Total days missed, games missed, injury count |
| **Transfer** | Number of transfers |
| **National** | International caps, international goals |

### 4. Model Training

Four models are trained and compared:
1. **Linear Regression** - Simple baseline
2. **Ridge Regression** - Regularized linear model
3. **Random Forest** - Ensemble of decision trees (BEST)
4. **Gradient Boosting** - Sequential ensemble learning

### 5. Evaluation

Models are evaluated on a held-out test set using:
- **MAE** (Mean Absolute Error): Average prediction error
- **RMSE** (Root Mean Squared Error): Penalizes large errors
- **R²** (R-squared): Variance explained by the model
- **MAPE** (Mean Absolute Percentage Error): Relative error

## Feature Engineering

### Key Features

1. **Age**: Player age calculated from date of birth
2. **Position Category**: Goalkeeper, Defender, Midfielder, Attacker
3. **Goals per 90**: Goals scored per 90 minutes played
4. **Assists per 90**: Assists per 90 minutes played
5. **Recent Form**: Performance in last 2 seasons
6. **Market Value Trend**: How value has changed over time
7. **Injury Impact**: Total days and games missed due to injury
8. **International Experience**: National team caps and goals

### Feature Importance

The most important features for predicting market value:
1. Previous market value
2. Age
3. Goals per 90 minutes
4. Total minutes played
5. Recent performance

## Model Performance

| Model | Test MAE | Test RMSE | Test R² | Test MAPE |
|-------|----------|-----------|---------|-----------|
| Linear Regression | 1.20M EUR | 3.15M EUR | 0.7807 | 136.1% |
| Ridge Regression | 1.20M EUR | 3.15M EUR | 0.7808 | 136.2% |
| **Random Forest** | **0.37M EUR** | **1.65M EUR** | **0.9394** | **27.6%** |
| Gradient Boosting | 0.39M EUR | 1.91M EUR | 0.9189 | 32.0% |

### What This Means

- **MAE of 0.37M EUR**: On average, predictions are off by 370,000 EUR
- **R² of 0.9394**: The model explains 93.94% of the variance in market values
- **MAPE of 27.6%**: Average percentage error is 27.6%

## Examples

### Example Predictions

```python
# Example: Predict market value for a player
# Player: 25-year-old attacker with 15 goals, 10 assists in 2500 minutes

player_features = {
    'age': 25,
    'height_m': 1.82,
    'position_Attacker': 1,
    'foot_right': 1,
    'total_goals': 15,
    'total_assists': 10,
    'total_minutes': 2500,
    'goals_per_90': 0.54,
    'assists_per_90': 0.36,
    # ... other features
}

# Prediction: ~15-25M EUR depending on other factors
```

## Future Improvements

1. **Future Value Prediction**: Predict market value 1 year ahead
2. **Web Interface**: Build a simple web app for predictions
3. **API Endpoint**: Create REST API for integration
4. **More Features**: Add team performance, league strength
5. **Deep Learning**: Experiment with neural networks
6. **Real-time Updates**: Connect to live data sources

## Data Source

Data is sourced from the [Transfermarkt Dataset](https://github.com/salimt/football-datasets) containing:
- 92,671 players
- 1,878,719 performance records
- 901,457 market value records
- 1,101,440 transfer records

## License

This project is for educational purposes. The data is sourced from Transfermarkt via the football-datasets repository.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

Built with Python, scikit-learn, and football data from Transfermarkt.
