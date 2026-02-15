"""
Feature engineering for Player Market Value Predictor.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime
import re

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class FeatureEngineer:
    """Create features for market value prediction."""
    
    def __init__(self, data: Dict[str, pd.DataFrame]):
        self.data = data
        self.features = None
    
    def _parse_height(self, height_str: str) -> Optional[float]:
        """Parse height string to float (in meters)."""
        if pd.isna(height_str) or height_str == 'N/A' or height_str == '':
            return None
        # Format: "1,84 m" or "1.84 m" or just "1.84"
        try:
            height_str = str(height_str).replace(',', '.').replace('m', '').strip()
            return float(height_str)
        except:
            return None
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string to datetime."""
        if pd.isna(date_str) or date_str == '-' or date_str == '':
            return None
        try:
            # Try different formats
            for fmt in ['%d.%m.%Y', '%Y-%m-%d', '%d/%m/%Y']:
                try:
                    return datetime.strptime(str(date_str), fmt)
                except:
                    continue
            return None
        except:
            return None
    
    def _calculate_age(self, dob: datetime, reference_date: datetime = None) -> Optional[int]:
        """Calculate age from date of birth."""
        if dob is None:
            return None
        if reference_date is None:
            reference_date = datetime(2025, 1, 1)  # Reference date for age calculation
        
        age = reference_date.year - dob.year
        if (reference_date.month, reference_date.day) < (dob.month, dob.day):
            age -= 1
        return age
    
    def _parse_minutes(self, minutes_str) -> int:
        """Parse minutes played string to integer."""
        if pd.isna(minutes_str) or minutes_str == '-' or minutes_str == '':
            return 0
        try:
            # Format: "1.580'" or "388'" or just a number
            minutes_str = str(minutes_str).replace("'", "").replace('.', '')
            return int(float(minutes_str))
        except:
            return 0
    
    def _parse_market_value(self, value: int) -> float:
        """Parse market value to millions of EUR."""
        if pd.isna(value):
            return np.nan
        return value / 1_000_000  # Convert to millions
    
    def _get_position_category(self, position: str) -> str:
        """Map position to category."""
        if pd.isna(position) or position == '':
            return 'Unknown'
        
        position = str(position).lower()
        
        if 'goalkeeper' in position:
            return 'Goalkeeper'
        elif 'centre-back' in position or 'center-back' in position or 'defender' in position:
            return 'Defender'
        elif 'midfield' in position:
            return 'Midfielder'
        elif 'winger' in position or 'forward' in position or 'striker' in position or 'attack' in position:
            return 'Attacker'
        else:
            return 'Unknown'
    
    def create_player_features(self) -> pd.DataFrame:
        """
        Create player-level features from all data sources.
        
        Returns a DataFrame with one row per player.
        """
        print("\n" + "=" * 50)
        print("Creating player features...")
        print("=" * 50)
        
        profiles = self.data['profiles'].copy()
        market_values = self.data['market_values'].copy()
        performances = self.data['performances'].copy()
        injuries = self.data['injuries'].copy()
        transfers = self.data['transfers'].copy()
        national = self.data['national_performances'].copy()
        
        # Start with profiles
        features = profiles[['player_id', 'player_name']].copy()
        
        # ============================================
        # 1. PLAYER PROFILE FEATURES
        # ============================================
        print("  Processing profile features...")
        
        # Age - column is 'date_of_birth' (lowercase with underscores)
        profiles['date_of_birth_parsed'] = profiles['date_of_birth'].apply(self._parse_date)
        features['age'] = profiles['date_of_birth_parsed'].apply(self._calculate_age)
        
        # Height - column is 'height'
        features['height_m'] = profiles['height'].apply(self._parse_height)
        
        # Position - column is 'position'
        features['position'] = profiles['position'].apply(self._get_position_category)
        
        # Foot - column is 'foot'
        features['foot'] = profiles['foot'].fillna('Unknown')
        
        # Citizenship - column is 'citizenship'
        features['citizenship'] = profiles['citizenship'].fillna('Unknown')
        
        # ============================================
        # 2. MARKET VALUE FEATURES
        # ============================================
        print("  Processing market value features...")
        
        # Get latest market value per player
        market_values['date_unix'] = pd.to_datetime(market_values['date_unix'])
        latest_values = market_values.sort_values('date_unix').groupby('player_id').last().reset_index()
        
        features = features.merge(
            latest_values[['player_id', 'value', 'date_unix']].rename(columns={
                'value': 'current_market_value_eur',
                'date_unix': 'market_value_date'
            }),
            on='player_id',
            how='left'
        )
        
        # Convert to millions
        features['current_market_value_m'] = features['current_market_value_eur'].apply(self._parse_market_value)
        
        # Calculate market value trend (change over last year)
        market_values_sorted = market_values.sort_values(['player_id', 'date_unix'])
        market_values_sorted['prev_value'] = market_values_sorted.groupby('player_id')['value'].shift(1)
        market_values_sorted['value_change'] = market_values_sorted['value'] - market_values_sorted['prev_value']
        
        # Get average value change
        value_changes = market_values_sorted.groupby('player_id').agg({
            'value_change': ['mean', 'std']
        }).reset_index()
        value_changes.columns = ['player_id', 'avg_value_change', 'std_value_change']
        
        features = features.merge(value_changes, on='player_id', how='left')
        
        # ============================================
        # 3. PERFORMANCE FEATURES
        # ============================================
        print("  Processing performance features...")
        
        # Parse minutes played
        performances['minutes_played_int'] = performances['minutes_played'].apply(self._parse_minutes)
        
        # Convert numeric columns
        for col in ['goals', 'assists', 'yellow_cards', 'second_yellow_cards', 'direct_red_cards']:
            performances[col] = pd.to_numeric(performances[col], errors='coerce').fillna(0)
        
        # Aggregate performance by player (career totals and recent)
        perf_agg = performances.groupby('player_id').agg({
            'goals': 'sum',
            'assists': 'sum',
            'yellow_cards': 'sum',
            'second_yellow_cards': 'sum',
            'direct_red_cards': 'sum',
            'minutes_played_int': 'sum',
            'season_name': 'count'  # Number of seasons
        }).reset_index()
        
        perf_agg.columns = [
            'player_id', 'total_goals', 'total_assists', 
            'total_yellow_cards', 'total_second_yellow', 'total_red_cards',
            'total_minutes', 'seasons_played'
        ]
        
        # Calculate per-90 metrics
        perf_agg['goals_per_90'] = perf_agg['total_goals'] / (perf_agg['total_minutes'] / 90 + 1e-6)
        perf_agg['assists_per_90'] = perf_agg['total_assists'] / (perf_agg['total_minutes'] / 90 + 1e-6)
        perf_agg['goal_contributions_per_90'] = perf_agg['goals_per_90'] + perf_agg['assists_per_90']
        
        features = features.merge(perf_agg, on='player_id', how='left')
        
        # Recent performance (last 2 seasons based on season_name)
        # Sort by season_name and get last 2 for each player
        recent_perf = performances.sort_values(['player_id', 'season_name']).groupby('player_id').tail(2)
        
        recent_perf_agg = recent_perf.groupby('player_id').agg({
            'goals': 'sum',
            'assists': 'sum',
            'minutes_played_int': 'sum'
        }).reset_index()
        
        recent_perf_agg.columns = ['player_id', 'recent_goals', 'recent_assists', 'recent_minutes']
        recent_perf_agg['recent_goals_per_90'] = recent_perf_agg['recent_goals'] / (recent_perf_agg['recent_minutes'] / 90 + 1e-6)
        recent_perf_agg['recent_assists_per_90'] = recent_perf_agg['recent_assists'] / (recent_perf_agg['recent_minutes'] / 90 + 1e-6)
        
        features = features.merge(recent_perf_agg, on='player_id', how='left')
        
        # ============================================
        # 4. INJURY FEATURES
        # ============================================
        print("  Processing injury features...")
        
        # Convert days_missed and games_missed to numeric
        injuries['days_missed'] = pd.to_numeric(injuries['days_missed'], errors='coerce').fillna(0)
        injuries['games_missed'] = pd.to_numeric(injuries['games_missed'], errors='coerce').fillna(0)
        
        injury_agg = injuries.groupby('player_id').agg({
            'days_missed': 'sum',
            'games_missed': 'sum',
            'season_name': 'count'  # Number of injury records
        }).reset_index()
        
        injury_agg.columns = ['player_id', 'total_days_missed', 'total_games_missed', 'injury_count']
        
        features = features.merge(injury_agg, on='player_id', how='left')
        
        # Fill NaN for players with no injuries
        features['total_days_missed'] = features['total_days_missed'].fillna(0)
        features['total_games_missed'] = features['total_games_missed'].fillna(0)
        features['injury_count'] = features['injury_count'].fillna(0)
        
        # ============================================
        # 5. TRANSFER FEATURES
        # ============================================
        print("  Processing transfer features...")
        
        transfer_agg = transfers.groupby('player_id').size().reset_index(name='transfer_count')
        
        features = features.merge(transfer_agg, on='player_id', how='left')
        features['transfer_count'] = features['transfer_count'].fillna(0)
        
        # ============================================
        # 6. NATIONAL TEAM FEATURES
        # ============================================
        print("  Processing national team features...")
        
        # Convert matches and goals to numeric
        national['matches'] = pd.to_numeric(national['matches'], errors='coerce').fillna(0)
        national['goals'] = pd.to_numeric(national['goals'], errors='coerce').fillna(0)
        
        national_agg = national.groupby('player_id').agg({
            'matches': 'sum',
            'goals': 'sum'
        }).reset_index()
        national_agg.columns = ['player_id', 'national_caps', 'national_goals']
        
        features = features.merge(national_agg, on='player_id', how='left')
        features['national_caps'] = features['national_caps'].fillna(0)
        features['national_goals'] = features['national_goals'].fillna(0)
        
        # ============================================
        # CLEAN UP
        # ============================================
        print("  Cleaning up features...")
        
        # Remove players without market value (our target)
        features = features.dropna(subset=['current_market_value_m'])
        
        # Remove players with invalid age
        features = features[features['age'].notna()]
        features = features[features['age'] <= config.MAX_AGE]
        
        # Fill remaining NaN values
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features[numeric_cols] = features[numeric_cols].fillna(0)
        
        print(f"\nCreated features for {len(features):,} players")
        print(f"Features shape: {features.shape}")
        
        self.features = features
        return features
    
    def get_feature_columns(self) -> List[str]:
        """Get list of feature columns for model training."""
        exclude_cols = [
            'player_id', 'player_name', 'current_market_value_eur', 
            'current_market_value_m', 'market_value_date'
        ]
        return [col for col in self.features.columns if col not in exclude_cols]
    
    def prepare_for_training(self) -> tuple:
        """
        Prepare features and target for model training.
        
        Returns:
            X: Feature matrix
            y: Target variable (market value in millions)
            feature_cols: List of feature column names
        """
        if self.features is None:
            self.create_player_features()
        
        feature_cols = self.get_feature_columns()
        
        # Separate numeric and categorical columns
        numeric_cols = self.features[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.features[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
        
        print(f"\nNumeric features: {len(numeric_cols)}")
        print(f"Categorical features: {len(categorical_cols)}")
        
        # Create dummy variables for categorical features
        features_encoded = pd.get_dummies(self.features[feature_cols], columns=categorical_cols, drop_first=True)
        
        X = features_encoded
        y = self.features['current_market_value_m']
        
        print(f"\nFinal feature matrix shape: {X.shape}")
        
        return X, y, list(X.columns)


if __name__ == "__main__":
    # Test feature engineering
    from loader import DataLoader, get_top_5_league_players, filter_data_for_top_leagues
    
    loader = DataLoader()
    data = loader.load_all_data()
    
    top_league_players = get_top_5_league_players(data)
    filtered_data = filter_data_for_top_leagues(data, top_league_players)
    
    engineer = FeatureEngineer(filtered_data)
    features = engineer.create_player_features()
    
    X, y, feature_cols = engineer.prepare_for_training()
    
    print("\nSample features:")
    print(features.head())
