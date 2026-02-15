"""
Test script for the Player Market Value Predictor pipeline.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.data.loader import DataLoader, get_top_5_league_players, filter_data_for_top_leagues
from src.data.feature_engineer import FeatureEngineer
from src.models.trainer import ModelTrainer

def main():
    print("=" * 60)
    print("Player Market Value Predictor - Test Pipeline")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    loader = DataLoader()
    data = loader.load_all_data()
    
    # Filter for Top 5 leagues
    print("\n2. Filtering for Top 5 European Leagues...")
    top_league_players = get_top_5_league_players(data)
    filtered_data = filter_data_for_top_leagues(data, top_league_players)
    
    # Create features
    print("\n3. Creating features...")
    engineer = FeatureEngineer(filtered_data)
    features = engineer.create_player_features()
    
    # Prepare for training
    print("\n4. Preparing for training...")
    X, y, feature_cols = engineer.prepare_for_training()
    
    # Train models
    print("\n5. Training models...")
    trainer = ModelTrainer(X, y, feature_cols)
    results = trainer.train_all_models()
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total players: {len(features):,}")
    print(f"Features: {len(feature_cols)}")
    print(f"\nBest model: {trainer.best_model_name}")
    print(f"Test MAE: {results[trainer.best_model_name]['test_mae']:.2f}M EUR")
    print(f"Test R²: {results[trainer.best_model_name]['test_r2']:.4f}")
    
    # Save model
    print("\n6. Saving model...")
    trainer.save_model()
    
    print("\n[SUCCESS] Pipeline completed successfully!")

if __name__ == "__main__":
    main()
