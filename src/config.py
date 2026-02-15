"""
Configuration settings for the Player Market Value Predictor.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import List


@dataclass
class Config:
    """Project configuration."""
    
    # Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATALAKE_PATH: Path = PROJECT_ROOT / "datalake" / "transfermarkt"
    MODELS_PATH: Path = PROJECT_ROOT / "models"
    NOTEBOOKS_PATH: Path = PROJECT_ROOT / "notebooks"
    
    # Data files
    PLAYER_PROFILES_FILE: str = "player_profiles.csv"
    PLAYER_MARKET_VALUE_FILE: str = "player_market_value.csv"
    PLAYER_PERFORMANCES_FILE: str = "player_performances.csv"
    PLAYER_INJURIES_FILE: str = "player_injuries.csv"
    TRANSFER_HISTORY_FILE: str = "transfer_history.csv"
    PLAYER_NATIONAL_PERFORMANCES_FILE: str = "player_national_performances.csv"
    TEAM_DETAILS_FILE: str = "team_details.csv"
    TEAM_COMPETITIONS_FILE: str = "team_competitions_seasons.csv"
    
    # Top 5 European Leagues (competition names to filter)
    TOP_5_LEAGUES: List[str] = None
    
    # Model settings
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    
    # Feature settings
    MINUTES_THRESHOLD: int = 90  # Minimum minutes played to include performance
    MAX_AGE: int = 45  # Maximum player age to include
    
    def __post_init__(self):
        self.TOP_5_LEAGUES = [
            "Premier League",
            "LaLiga", 
            "Bundesliga",
            "Serie A",
            "Ligue 1"
        ]
        
        # Create directories if they don't exist
        self.MODELS_PATH.mkdir(parents=True, exist_ok=True)
        self.NOTEBOOKS_PATH.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()
