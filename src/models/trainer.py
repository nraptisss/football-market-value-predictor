"""
Model training for Player Market Value Predictor.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class ModelTrainer:
    """Train and evaluate market value prediction models."""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series, feature_cols: List[str]):
        self.X = X
        self.y = y
        self.feature_cols = feature_cols
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = None
    
    def split_data(self, test_size: float = None, random_state: int = None) -> Tuple:
        """Split data into train and test sets."""
        test_size = test_size or config.TEST_SIZE
        random_state = random_state or config.RANDOM_STATE
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, 
            test_size=test_size, 
            random_state=random_state
        )
        
        print(f"Training set: {X_train.shape[0]:,} samples")
        print(f"Test set: {X_test.shape[0]:,} samples")
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return X_train, X_test, y_train, y_test
    
    def _get_models(self) -> Dict[str, Any]:
        """Get dictionary of models to train."""
        return {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=config.RANDOM_STATE
            )
        }
    
    def train_all_models(self) -> Dict:
        """Train all models and return results."""
        if not hasattr(self, 'X_train'):
            self.split_data()
        
        print("\n" + "=" * 50)
        print("Training models...")
        print("=" * 50)
        
        models = self._get_models()
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Create pipeline with scaling
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            
            # Train
            pipeline.fit(self.X_train, self.y_train)
            
            # Predict
            y_pred_train = pipeline.predict(self.X_train)
            y_pred_test = pipeline.predict(self.X_test)
            
            # Calculate metrics
            train_mae = np.mean(np.abs(self.y_train - y_pred_train))
            test_mae = np.mean(np.abs(self.y_test - y_pred_test))
            
            train_rmse = np.sqrt(np.mean((self.y_train - y_pred_train) ** 2))
            test_rmse = np.sqrt(np.mean((self.y_test - y_pred_test) ** 2))
            
            train_r2 = 1 - np.sum((self.y_train - y_pred_train) ** 2) / np.sum((self.y_train - self.y_train.mean()) ** 2)
            test_r2 = 1 - np.sum((self.y_test - y_pred_test) ** 2) / np.sum((self.y_test - self.y_test.mean()) ** 2)
            
            # MAPE (avoid division by zero)
            mask = self.y_test > 0.1  # Only for values > 100k EUR
            test_mape = np.mean(np.abs((self.y_test[mask] - y_pred_test[mask]) / self.y_test[mask])) * 100
            
            self.results[name] = {
                'model': pipeline,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'test_mape': test_mape
            }
            
            print(f"  Train MAE: {train_mae:.2f}M EUR, R²: {train_r2:.4f}")
            print(f"  Test MAE:  {test_mae:.2f}M EUR, R²: {test_r2:.4f}")
            print(f"  Test RMSE: {test_rmse:.2f}M EUR")
            print(f"  Test MAPE: {test_mape:.1f}%")
        
        # Find best model
        best_name = min(self.results.keys(), key=lambda x: self.results[x]['test_mae'])
        self.best_model = self.results[best_name]['model']
        self.best_model_name = best_name
        
        print(f"\n{'=' * 50}")
        print(f"Best model: {best_name}")
        print(f"Test MAE: {self.results[best_name]['test_mae']:.2f}M EUR")
        print(f"Test R²: {self.results[best_name]['test_r2']:.4f}")
        print(f"{'=' * 50}")
        
        return self.results
    
    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """Get feature importance for a model."""
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not found. Train models first.")
        
        pipeline = self.results[model_name]['model']
        model = pipeline.named_steps['model']
        
        # Check if model has feature_importances_ attribute
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
        else:
            print(f"Model {model_name} does not support feature importance")
            return None
        
        # Create DataFrame
        feature_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def save_model(self, model_name: str = None, filepath: str = None):
        """Save a trained model to disk."""
        if model_name is None:
            model_name = self.best_model_name
        
        if filepath is None:
            filepath = config.MODELS_PATH / f"{model_name.lower().replace(' ', '_')}.joblib"
        
        model_data = {
            'model': self.results[model_name]['model'],
            'feature_cols': self.feature_cols,
            'model_name': model_name,
            'metrics': {
                'test_mae': self.results[model_name]['test_mae'],
                'test_rmse': self.results[model_name]['test_rmse'],
                'test_r2': self.results[model_name]['test_r2'],
                'test_mape': self.results[model_name]['test_mape']
            }
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        model_data = joblib.load(filepath)
        return model_data
    
    def predict(self, X: pd.DataFrame, model_name: str = None) -> np.ndarray:
        """Make predictions using a trained model."""
        if model_name is None:
            model_name = self.best_model_name
        
        pipeline = self.results[model_name]['model']
        return pipeline.predict(X)


def train_xgboost_model(X_train, y_train, X_test, y_test):
    """Train XGBoost model (optional, requires xgboost)."""
    try:
        import xgboost as xgb
        
        print("\nTraining XGBoost...")
        
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
        
        print(f"  Test MAE: {mae:.2f}M EUR")
        print(f"  Test RMSE: {rmse:.2f}M EUR")
        print(f"  Test R²: {r2:.4f}")
        
        return model, {'mae': mae, 'rmse': rmse, 'r2': r2}
    
    except ImportError:
        print("XGBoost not installed. Skipping.")
        return None, None


def train_lightgbm_model(X_train, y_train, X_test, y_test):
    """Train LightGBM model (optional, requires lightgbm)."""
    try:
        import lightgbm as lgb
        
        print("\nTraining LightGBM...")
        
        model = lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
        
        print(f"  Test MAE: {mae:.2f}M EUR")
        print(f"  Test RMSE: {rmse:.2f}M EUR")
        print(f"  Test R²: {r2:.4f}")
        
        return model, {'mae': mae, 'rmse': rmse, 'r2': r2}
    
    except ImportError:
        print("LightGBM not installed. Skipping.")
        return None, None


if __name__ == "__main__":
    # Test training
    from data.loader import DataLoader, get_top_5_league_players, filter_data_for_top_leagues
    from data.feature_engineer import FeatureEngineer
    
    loader = DataLoader()
    data = loader.load_all_data()
    
    top_league_players = get_top_5_league_players(data)
    filtered_data = filter_data_for_top_leagues(data, top_league_players)
    
    engineer = FeatureEngineer(filtered_data)
    features = engineer.create_player_features()
    X, y, feature_cols = engineer.prepare_for_training()
    
    trainer = ModelTrainer(X, y, feature_cols)
    results = trainer.train_all_models()
    
    # Get feature importance
    importance = trainer.get_feature_importance()
    print("\nTop 10 most important features:")
    print(importance.head(10))
    
    # Save best model
    trainer.save_model()
