# Player Market Value Predictor - Project Plan

## Overview

Build a Machine Learning system to predict football player market values using the Transfermarkt dataset. The system will analyze player profiles, performance statistics, injury history, and transfer data to estimate current and future market values.

---

## Data Sources & Features

### Primary Datasets

| Dataset | Records | Key Features for Prediction |
|---------|---------|----------------------------|
| `player_profiles.csv` | 92,671 | Age, position, height, foot, citizenship, contract info |
| `player_market_value.csv` | 901,457 | Historical market values (target variable) |
| `player_performances.csv` | 1,878,719 | Goals, assists, minutes, cards, clean sheets |
| `player_injuries.csv` | 143,195 | Injury history, days/games missed |
| `transfer_history.csv` | 1,101,440 | Transfer fees, club movements |
| `player_national_performances.csv` | 92,701 | International caps and goals |
| `team_details.csv` | 2,175 | Club league level, competition |

### Feature Engineering

```mermaid
flowchart TD
    subgraph Player_Profile_Features
        A1[Age]
        A2[Position Category]
        A3[Height]
        A4[Preferred Foot]
        A5[Citizenship/League]
        A6[Contract Years Remaining]
    end
    
    subgraph Performance_Features
        B1[Goals per 90 min]
        B2[Assists per 90 min]
        B3[Minutes Played]
        B4[Yellow/Red Cards]
        B5[Clean Sheets - GK]
        B6[PPG - Points Per Game]
    end
    
    subgraph Market_Features
        C1[Previous Market Value]
        C2[Value Change Rate]
        C3[Transfer History Count]
        C4[Last Transfer Fee]
    end
    
    subgraph Injury_Features
        D1[Total Days Missed]
        D2[Injury Count]
        D3[Games Missed]
        D4[Recent Injury Status]
    end
    
    subgraph Team_Features
        E1[League Level]
        E2[Team Competition Tier]
        E3[National Team Caps]
    end
    
    F[Feature Vector] --> G[ML Model]
    
    A1 & A2 & A3 & A4 & A5 & A6 --> F
    B1 & B2 & B3 & B4 & B5 & B6 --> F
    C1 & C2 & C3 & C4 --> F
    D1 & D2 & D3 & D4 --> F
    E1 & E2 & E3 --> F
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Data_Layer
        A[CSV Files] --> B[Data Loader]
        B --> C[Data Preprocessor]
    end
    
    subgraph Feature_Engineering
        C --> D[Feature Builder]
        D --> E[Feature Scaler]
        E --> F[Train/Test Split]
    end
    
    subgraph Model_Layer
        F --> G[Model Trainer]
        G --> H[Model Evaluator]
        H --> I[Hyperparameter Tuning]
        I --> J[Best Model Selection]
    end
    
    subgraph Prediction_Layer
        J --> K[Prediction API]
        K --> L[Web Interface/CLI]
    end
```

---

## Project Structure

```
football-datasets/
├── datalake/                    # Raw data (already exists)
│   └── transfermarkt/
│       ├── player_profiles/
│       ├── player_market_value/
│       ├── player_performances/
│       ├── player_injuries/
│       ├── transfer_history/
│       └── ...
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── config.py               # Configuration settings
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py           # Data loading utilities
│   │   ├── preprocessor.py     # Data cleaning and preprocessing
│   │   └── feature_engineer.py # Feature engineering
│   ├── models/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Model training
│   │   ├── evaluator.py        # Model evaluation
│   │   └── predictor.py        # Prediction functions
│   └── api/
│       ├── __init__.py
│       └── app.py              # FastAPI/Flask API
│
├── notebooks/                   # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── tests/                       # Unit tests
│   ├── test_data.py
│   ├── test_features.py
│   └── test_models.py
│
├── models/                      # Saved model files
│   └── .gitkeep
│
├── requirements.txt             # Python dependencies
├── setup.py                     # Package setup
├── Makefile                     # Common commands
└── README.md                    # Project documentation
```

---

## Implementation Steps

### Phase 1: Setup & Data Exploration
1. Create project structure and virtual environment
2. Install dependencies (pandas, scikit-learn, xgboost, etc.)
3. Load and explore each dataset
4. Understand data quality and missing values
5. Analyze target variable distribution (market values)

### Phase 2: Data Preprocessing
1. Clean and normalize player profiles
2. Aggregate performance data by season
3. Calculate derived metrics (goals per 90, etc.)
4. Handle missing values appropriately
5. Merge datasets on player_id

### Phase 3: Feature Engineering
1. Create age-based features
2. Calculate performance metrics per position
3. Build injury impact features
4. Encode categorical variables (position, citizenship)
5. Create historical value trend features
6. Normalize/scale numerical features

### Phase 4: Model Development
1. Split data temporally (train on older, test on newer)
2. Train baseline models (Linear Regression, Random Forest)
3. Train advanced models (XGBoost, LightGBM)
4. Evaluate using MAE, RMSE, R², MAPE
5. Perform hyperparameter tuning
6. Analyze feature importance

### Phase 5: Prediction Interface
1. Create prediction API endpoint
2. Build simple CLI tool
3. Add model serialization/loading
4. Create usage documentation

---

## Model Selection

### Candidates

| Model | Pros | Cons |
|-------|------|------|
| **Linear Regression** | Simple, interpretable baseline | May not capture non-linear relationships |
| **Random Forest** | Handles non-linearity, feature importance | Can overfit, slower inference |
| **XGBoost** | State-of-art for tabular data, fast | Requires careful tuning |
| **LightGBM** | Fast training, handles large data | Can overfit on small data |
| **CatBoost** | Great with categorical features | Slower training |

### Recommended Approach
1. Start with **Random Forest** as baseline
2. Progress to **XGBoost/LightGBM** for better performance
3. Consider **ensemble** of top models

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **MAE** | Mean Absolute Error | < 500K EUR |
| **RMSE** | Root Mean Squared Error | < 1M EUR |
| **R²** | Coefficient of Determination | > 0.85 |
| **MAPE** | Mean Absolute Percentage Error | < 30% |

---

## Dependencies

```
# Core
pandas>=2.0.0
numpy>=1.24.0

# Machine Learning
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# API
fastapi>=0.100.0
uvicorn>=0.23.0

# Development
jupyter>=1.0.0
pytest>=7.4.0
black>=23.0.0
```

---

## Confirmed Requirements

### Prediction Target
✅ **Both current and future market value prediction**
- Model 1: Predict current market value using latest player data
- Model 2: Project future market value (1 year ahead) based on current data and trends

### Scope
✅ **Top 5 European leagues only**
- Premier League (England)
- La Liga (Spain)
- Bundesliga (Germany)
- Serie A (Italy)
- Ligue 1 (France)

This provides more focused, cleaner data with consistent market dynamics.

### Interface
✅ **Jupyter notebooks for analysis + saved model**
- Interactive exploration and model development
- Saved trained models for later use
- Feature importance analysis included
- SHAP values for prediction interpretability

---

## Refined Implementation Plan

### Phase 1: Setup & Data Preparation
1. Create project structure and virtual environment
2. Install dependencies
3. Filter data for Top 5 European leagues
4. Explore and understand data quality

### Phase 2: Feature Engineering
1. Player demographics (age, position, height, foot)
2. Performance metrics (goals, assists, minutes per 90)
3. Market history (previous values, trend)
4. Injury impact features
5. Team/league features

### Phase 3: Model Development
1. Train current value prediction model
2. Train future value projection model
3. Evaluate and compare models
4. Feature importance analysis

### Phase 4: Analysis & Documentation
1. Jupyter notebooks with full analysis
2. Save trained models
3. Document findings and usage

---

## Ready for Implementation

This plan is ready to be implemented. Switch to Code mode to begin building the solution.
