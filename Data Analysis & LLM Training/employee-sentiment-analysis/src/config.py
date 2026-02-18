"""Configuration file for the Employee Sentiment Analysis project"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration settings for the project"""
    
    # Base paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / 'data'
    RAW_DATA_DIR = DATA_DIR / 'raw'
    PROCESSED_DATA_DIR = DATA_DIR / 'processed'
    SAMPLE_DATA_DIR = DATA_DIR / 'sample'
    
    OUTPUT_DIR = BASE_DIR / 'outputs'
    VIZ_DIR = BASE_DIR / 'visualizations'
    
    # Ensure directories exist
    for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
                     SAMPLE_DATA_DIR, OUTPUT_DIR, VIZ_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # File paths
    TEST_DATA_PATH = os.getenv('DATA_PATH', str(RAW_DATA_DIR / 'test.csv'))
    LABELED_DATA_PATH = PROCESSED_DATA_DIR / 'labeled_data.csv'
    
    # Sentiment Analysis Settings
    SENTIMENT_MODEL = os.getenv('SENTIMENT_MODEL', 
                                'distilbert-base-uncased-finetuned-sst-2-english')
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', 32))
    MAX_LENGTH = int(os.getenv('MAX_LENGTH', 512))
    
    # Analysis Parameters
    FLIGHT_RISK_THRESHOLD = int(os.getenv('FLIGHT_RISK_THRESHOLD', 4))
    ROLLING_WINDOW_DAYS = int(os.getenv('ROLLING_WINDOW_DAYS', 30))
    
    # Sentiment Scores
    SENTIMENT_SCORES = {
        'Positive': 1,
        'Negative': -1,
        'Neutral': 0
    }
    
    # Visualization Settings
    FIGURE_SIZE = (12, 6)
    COLOR_PALETTE = 'Set2'
    DPI = 300
    
    @classmethod
    def get_output_path(cls, filename):
        """Get output file path"""
        return cls.OUTPUT_DIR / filename
    
    @classmethod
    def get_viz_path(cls, filename):
        """Get visualization file path"""
        return cls.VIZ_DIR / filename
