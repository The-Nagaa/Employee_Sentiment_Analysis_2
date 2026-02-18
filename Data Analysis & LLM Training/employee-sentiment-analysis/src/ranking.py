"""Employee ranking utilities (class-based)."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from .config import Config

logger = logging.getLogger(__name__)


class EmployeeRanker:
    """Generate monthly rankings and simple visualizations from monthly scores."""

    def __init__(self, monthly_scores_df: pd.DataFrame):
        # Expect columns: employee_id, year_month, monthly_score
        self.monthly_scores = monthly_scores_df.copy()
        if 'monthly_score' not in self.monthly_scores.columns and 'score' in self.monthly_scores.columns:
            self.monthly_scores = self.monthly_scores.rename(columns={'score': 'monthly_score'})

    def get_all_monthly_rankings(self, n: int = 3):
        df = self.monthly_scores.copy()
        df['rank'] = df.groupby('year_month')['monthly_score'].rank(method='dense', ascending=False).astype(int)

        positive = df[df['rank'] <= n].sort_values(['year_month', 'rank'])
        negative = df.sort_values(['year_month', 'monthly_score']).groupby('year_month').head(n)
        negative['rank'] = negative.groupby('year_month')['monthly_score'].rank(method='dense', ascending=True).astype(int)

        return positive.reset_index(drop=True), negative.reset_index(drop=True)

    def save_rankings(self, output_dir: str | Path):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'monthly_rankings.csv'
        self.monthly_scores.to_csv(path, index=False)
        logger.info(f"Saved monthly rankings to {path}")
        return path

    def create_ranking_visualization(self, year_month: str, save_path: str | Path):
        df = self.monthly_scores[self.monthly_scores['year_month'] == year_month].sort_values('monthly_score', ascending=False)
        if df.empty:
            raise ValueError(f'No data for month: {year_month}')

        plt.figure(figsize=Config.FIGURE_SIZE)
        sns.barplot(data=df, x='monthly_score', y='employee_id', palette=Config.COLOR_PALETTE)
        plt.title(f'Employee scores — {year_month}')
        plt.tight_layout()
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=Config.DPI)
        plt.close()
        logger.info(f"Saved ranking visualization to {save_path}")
        return save_path
