"""Exploratory Data Analysis utilities (class-based)."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from .config import Config

logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """Perform EDA on labeled employee message data and save visualizations."""

    def __init__(self, df: pd.DataFrame, output_dir: str | Path = None):
        self.df = df.copy()
        # normalize timestamp/year_month
        if 'timestamp' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
            self.df['year_month'] = self.df['timestamp'].dt.to_period('M').astype(str)
        elif 'date' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['date'])
            self.df['year_month'] = self.df['timestamp'].dt.to_period('M').astype(str)

        self.output_dir = Path(output_dir or Config.VIZ_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def basic_statistics(self) -> pd.DataFrame:
        """Return descriptive statistics for the dataset."""
        return self.df.describe(include='all')

    def plot_sentiment_distribution(self, save: bool = True, save_path: str | Path = None):
        """Create and optionally save a sentiment distribution plot."""
        path = Path(save_path or self.output_dir / 'sentiment_distribution.png')
        plt.figure(figsize=Config.FIGURE_SIZE)
        if 'sentiment' in self.df.columns:
            order = self.df['sentiment'].value_counts().index
            sns.countplot(data=self.df, x='sentiment', order=order, palette=Config.COLOR_PALETTE)
            plt.title('Sentiment distribution')
            plt.ylabel('Count')
        elif 'sentiment_score' in self.df.columns:
            sns.histplot(self.df['sentiment_score'].dropna(), kde=True)
            plt.title('Sentiment score distribution')
        else:
            plt.text(0.5, 0.5, 'No sentiment column found', ha='center')

        plt.tight_layout()
        if save:
            plt.savefig(path, dpi=Config.DPI)
            plt.close()
            logger.info(f"Saved: {path}")
            return path
        return plt.gcf()

    def plot_temporal_trends(self, save: bool = True, save_path: str | Path = None):
        """Plot sentiment trend over time (monthly aggregation)."""
        path = Path(save_path or self.output_dir / 'temporal_trends.png')
        df = self.df.copy()
        if 'year_month' not in df.columns:
            if 'timestamp' in df.columns:
                df['year_month'] = df['timestamp'].dt.to_period('M').astype(str)
            else:
                raise ValueError('No date/timestamp column for temporal trends')

        if 'sentiment_score' not in df.columns and 'sentiment' in df.columns:
            df['sentiment_score'] = df['sentiment'].map(Config.SENTIMENT_SCORES).fillna(0)

        monthly = df.groupby('year_month')['sentiment_score'].mean().reset_index()
        plt.figure(figsize=Config.FIGURE_SIZE)
        sns.lineplot(data=monthly, x='year_month', y='sentiment_score', marker='o')
        plt.xticks(rotation=45)
        plt.title('Monthly average sentiment score')
        plt.tight_layout()
        if save:
            plt.savefig(path, dpi=Config.DPI)
            plt.close()
            logger.info(f"Saved: {path}")
            return path
        return plt.gcf()

    def plot_employee_activity(self, top_n: int = 10, save: bool = True, save_path: str | Path = None):
        """Plot top-N most active employees by message count."""
        path = Path(save_path or self.output_dir / 'employee_activity.png')
        if 'employee_id' not in self.df.columns:
            raise ValueError('employee_id column required')

        top = self.df['employee_id'].value_counts().head(top_n).reset_index()
        top.columns = ['employee_id', 'count']
        plt.figure(figsize=Config.FIGURE_SIZE)
        sns.barplot(data=top, x='count', y='employee_id', palette=Config.COLOR_PALETTE)
        plt.title(f'Top {top_n} active employees')
        plt.tight_layout()
        if save:
            plt.savefig(path, dpi=Config.DPI)
            plt.close()
            logger.info(f"Saved: {path}")
            return path
        return plt.gcf()

    def plot_message_characteristics(self, save: bool = True, save_path: str | Path = None):
        """Plots message length and word count distributions."""
        path = Path(save_path or self.output_dir / 'message_characteristics.png')
        plt.figure(figsize=Config.FIGURE_SIZE)
        fig, axes = plt.subplots(1, 2, figsize=Config.FIGURE_SIZE)

        if 'message_length' in self.df.columns:
            sns.histplot(self.df['message_length'].dropna(), kde=True, ax=axes[0])
            axes[0].set_title('Message length')
        else:
            axes[0].text(0.5, 0.5, 'message_length not available', ha='center')

        if 'word_count' in self.df.columns:
            sns.histplot(self.df['word_count'].dropna(), kde=True, ax=axes[1])
            axes[1].set_title('Word count')
        else:
            axes[1].text(0.5, 0.5, 'word_count not available', ha='center')

        plt.tight_layout()
        if save:
            plt.savefig(path, dpi=Config.DPI)
            plt.close()
            logger.info(f"Saved: {path}")
            return path
        return plt.gcf()
