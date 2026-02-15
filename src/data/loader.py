"""
Data loading utilities for the Player Market Value Predictor.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, List
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class DataLoader:
    """Load and cache football datasets."""
    
    def __init__(self, datalake_path: Optional[Path] = None):
        self.datalake_path = datalake_path or config.DATALAKE_PATH
        self._cache = {}
    
    def _load_csv(self, folder: str, filename: str) -> pd.DataFrame:
        """Load a CSV file with caching."""
        cache_key = f"{folder}/{filename}"
        if cache_key not in self._cache:
            file_path = self.datalake_path / folder / filename
            print(f"Loading {file_path}...")
            self._cache[cache_key] = pd.read_csv(file_path, low_memory=False)
            print(f"  Loaded {len(self._cache[cache_key]):,} rows")
        return self._cache[cache_key].copy()
    
    def load_player_profiles(self) -> pd.DataFrame:
        """Load player profiles dataset."""
        return self._load_csv("player_profiles", config.PLAYER_PROFILES_FILE)
    
    def load_player_market_values(self) -> pd.DataFrame:
        """Load player market values dataset."""
        return self._load_csv("player_market_value", config.PLAYER_MARKET_VALUE_FILE)
    
    def load_player_performances(self) -> pd.DataFrame:
        """Load player performances dataset."""
        return self._load_csv("player_performances", config.PLAYER_PERFORMANCES_FILE)
    
    def load_player_injuries(self) -> pd.DataFrame:
        """Load player injuries dataset."""
        return self._load_csv("player_injuries", config.PLAYER_INJURIES_FILE)
    
    def load_transfer_history(self) -> pd.DataFrame:
        """Load transfer history dataset."""
        return self._load_csv("transfer_history", config.TRANSFER_HISTORY_FILE)
    
    def load_player_national_performances(self) -> pd.DataFrame:
        """Load player national team performances dataset."""
        return self._load_csv("player_national_performances", config.PLAYER_NATIONAL_PERFORMANCES_FILE)
    
    def load_team_details(self) -> pd.DataFrame:
        """Load team details dataset."""
        return self._load_csv("team_details", config.TEAM_DETAILS_FILE)
    
    def load_team_competitions(self) -> pd.DataFrame:
        """Load team competitions seasons dataset."""
        return self._load_csv("team_competitions_seasons", config.TEAM_COMPETITIONS_FILE)
    
    def load_all_data(self) -> dict:
        """Load all datasets into a dictionary."""
        print("=" * 50)
        print("Loading all datasets...")
        print("=" * 50)
        
        return {
            'profiles': self.load_player_profiles(),
            'market_values': self.load_player_market_values(),
            'performances': self.load_player_performances(),
            'injuries': self.load_player_injuries(),
            'transfers': self.load_transfer_history(),
            'national_performances': self.load_player_national_performances(),
            'team_details': self.load_team_details(),
            'team_competitions': self.load_team_competitions()
        }


def get_top_5_league_players(data: dict) -> pd.DataFrame:
    """
    Filter players from Top 5 European leagues.
    
    Returns a DataFrame of player_ids who play or played in Top 5 leagues.
    """
    print("\n" + "=" * 50)
    print("Filtering for Top 5 European Leagues...")
    print("=" * 50)
    
    # Get unique competition names from performances
    performances = data['performances']
    
    # Competition patterns for Top 5 leagues (case-insensitive matching)
    competition_patterns = [
        "premier league",
        "laliga", "la liga",
        "bundesliga",
        "serie a",
        "ligue 1"
    ]
    
    # Filter performances for top leagues using case-insensitive matching
    mask = performances['competition_name'].str.lower().apply(
        lambda x: any(pattern in str(x).lower() for pattern in competition_patterns) if pd.notna(x) else False
    )
    top_league_performances = performances[mask]
    
    # Get unique player_ids
    top_league_players = top_league_performances['player_id'].unique()
    
    print(f"Found {len(top_league_players):,} unique players from Top 5 leagues")
    
    return top_league_players


def filter_data_for_top_leagues(data: dict, player_ids: List[int]) -> dict:
    """
    Filter all datasets for players from Top 5 leagues.
    """
    print("\n" + "=" * 50)
    print("Filtering all datasets for Top 5 league players...")
    print("=" * 50)
    
    filtered = {}
    
    # Filter profiles
    filtered['profiles'] = data['profiles'][
        data['profiles']['player_id'].isin(player_ids)
    ].copy()
    print(f"Profiles: {len(filtered['profiles']):,} rows")
    
    # Filter market values
    filtered['market_values'] = data['market_values'][
        data['market_values']['player_id'].isin(player_ids)
    ].copy()
    print(f"Market values: {len(filtered['market_values']):,} rows")
    
    # Filter performances
    filtered['performances'] = data['performances'][
        data['performances']['player_id'].isin(player_ids)
    ].copy()
    print(f"Performances: {len(filtered['performances']):,} rows")
    
    # Filter injuries
    filtered['injuries'] = data['injuries'][
        data['injuries']['player_id'].isin(player_ids)
    ].copy()
    print(f"Injuries: {len(filtered['injuries']):,} rows")
    
    # Filter transfers
    filtered['transfers'] = data['transfers'][
        data['transfers']['player_id'].isin(player_ids)
    ].copy()
    print(f"Transfers: {len(filtered['transfers']):,} rows")
    
    # Filter national performances
    filtered['national_performances'] = data['national_performances'][
        data['national_performances']['player_id'].isin(player_ids)
    ].copy()
    print(f"National performances: {len(filtered['national_performances']):,} rows")
    
    return filtered


if __name__ == "__main__":
    # Test the loader
    loader = DataLoader()
    data = loader.load_all_data()
    
    # Get top 5 league players
    top_league_players = get_top_5_league_players(data)
    
    # Filter data
    filtered_data = filter_data_for_top_leagues(data, top_league_players)
