"""Sentiment scoring utilities (class-based)."""

import pandas as pd
from .config import Config
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class SentimentScorer:
    """Calculate monthly and cumulative sentiment scores for employees."""

    def __init__(self, df: pd.DataFrame, score_mapping: dict | None = None):
        self.df = df.copy()
        self.score_mapping = score_mapping or Config.SENTIMENT_SCORES

        # Normalize timestamps and year_month
        if 'timestamp' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
            self.df['year_month'] = self.df['timestamp'].dt.to_period('M').astype(str)
        elif 'date' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['date'])
            self.df['year_month'] = self.df['timestamp'].dt.to_period('M').astype(str)

        # Ensure sentiment_score exists (map labels to numeric)
        if 'sentiment_score' not in self.df.columns and 'sentiment' in self.df.columns:
            self.df['sentiment_score'] = self.df['sentiment'].map(self.score_mapping).fillna(0)

        self.monthly_scores_df = None

    def calculate_monthly_scores(self) -> pd.DataFrame:
        """Return DataFrame with columns: employee_id, year_month, monthly_score."""
        if 'employee_id' not in self.df.columns:
            raise ValueError('employee_id column required')

        agg = self.df.groupby(['employee_id', 'year_month'])['sentiment_score'].sum().reset_index()
        agg = agg.rename(columns={'sentiment_score': 'monthly_score'})
        self.monthly_scores_df = agg
        logger.info('Calculated monthly scores')
        return agg

    def calculate_cumulative_scores(self) -> pd.DataFrame:
        """Return monthly scores with an added `cumulative_score` per employee."""
        if self.monthly_scores_df is None:
            self.calculate_monthly_scores()

        df = self.monthly_scores_df.copy()
        df = df.sort_values(['employee_id', 'year_month'])
        df['cumulative_score'] = df.groupby('employee_id')['monthly_score'].cumsum()
        return df

    def save_scores(self, path: str | Path):
        """Save monthly scores to CSV."""
        if self.monthly_scores_df is None:
            self.calculate_monthly_scores()

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.monthly_scores_df.to_csv(path, index=False)
        logger.info(f"Monthly scores saved to {path}")
        return path
