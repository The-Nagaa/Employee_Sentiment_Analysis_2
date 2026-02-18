"""Flight risk identification (class-based)."""

import pandas as pd
from pathlib import Path
import logging
from .config import Config

logger = logging.getLogger(__name__)


class FlightRiskAnalyzer:
    """Identify employees who show repeated negative signals within a rolling window."""

    def __init__(self, df: pd.DataFrame, threshold: int = Config.FLIGHT_RISK_THRESHOLD, window_days: int = Config.ROLLING_WINDOW_DAYS):
        self.df = df.copy()
        if 'timestamp' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        elif 'date' in self.df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['date'])

        self.threshold = threshold
        self.window_days = window_days

    def get_flight_risk_details(self) -> pd.DataFrame:
        """Return a DataFrame of employees who meet the flight-risk criteria."""
        details = []
        df = self.df.copy()
        df = df.sort_values('timestamp')

        for emp, g in df.groupby('employee_id'):
            neg = g[g['sentiment'].str.lower() == 'negative'] if 'sentiment' in g.columns else g[g.get('sentiment_score', 0) < 0]
            if neg.empty:
                continue

            # create a daily count series of negative messages
            s = neg.set_index('timestamp').resample('1D').size()
            rolling = s.rolling(window=self.window_days, min_periods=1).sum()
            hits = rolling[rolling >= self.threshold]
            if not hits.empty:
                first_hit = hits.index[0]
                details.append({
                    'employee_id': emp,
                    'first_risk_date': pd.to_datetime(first_hit).date(),
                    'risk_count': int(hits.iloc[0])
                })

        return pd.DataFrame(details)

    def create_flight_risk_report(self, path: str | Path):
        df = self.get_flight_risk_details()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Flight risk report saved to {path}")
        return path

    def visualize_flight_risk(self, save_path: str | Path):
        df = self.get_flight_risk_details()
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if df.empty:
            logger.info('No flight-risk employees to visualize')
            return None

        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=Config.FIGURE_SIZE)
        sns.barplot(data=df, x='risk_count', y='employee_id', palette=Config.COLOR_PALETTE)
        plt.title('Flight risk employees')
        plt.tight_layout()
        plt.savefig(save_path, dpi=Config.DPI)
        plt.close()
        logger.info(f"Saved flight risk visualization to {save_path}")
        return save_path
