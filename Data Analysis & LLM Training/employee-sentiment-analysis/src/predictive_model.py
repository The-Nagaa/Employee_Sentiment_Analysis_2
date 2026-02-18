"""Predictive modeling utilities (SentimentPredictor class)."""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from pathlib import Path
import joblib
import logging
from .config import Config

logger = logging.getLogger(__name__)


class SentimentPredictor:
    """Prepare features, train and evaluate a simple regression model to predict sentiment score."""

    def __init__(self, df: pd.DataFrame, target_col: str = 'sentiment_score'):
        self.df = df.copy()
        self.target_col = target_col
        self.model = None
        self.feature_columns = None

        if 'sentiment_score' not in self.df.columns and 'sentiment' in self.df.columns:
            self.df['sentiment_score'] = self.df['sentiment'].map(Config.SENTIMENT_SCORES).fillna(0)

        # basic text-derived features
        if 'message_length' not in self.df.columns and 'message' in self.df.columns:
            self.df['message_length'] = self.df['message'].astype(str).str.len()
        if 'word_count' not in self.df.columns and 'message' in self.df.columns:
            self.df['word_count'] = self.df['message'].astype(str).str.split().str.len()

    def prepare_features(self, include_employee_id: bool = True) -> pd.DataFrame:
        """Return feature DataFrame and set feature_columns attribute."""
        cols = []
        for c in ['message_length', 'word_count', 'sentiment_confidence']:
            if c in self.df.columns:
                cols.append(c)

        X = self.df[cols].fillna(0).copy()

        if include_employee_id and 'employee_id' in self.df.columns:
            # label encode employee_id to keep dimensionality low
            X['employee_id_enc'] = pd.factorize(self.df['employee_id'])[0]
            cols.append('employee_id_enc')

        self.feature_columns = cols
        return X

    def split_data(self, X: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        y = self.df[self.target_col]
        return train_test_split(X, y, test_size=test_size, random_state=random_state)

    def train_model(self, test_size: float = 0.2, random_state: int = 42):
        X = self.prepare_features()
        X_train, X_test, y_train, y_test = self.split_data(X, test_size=test_size, random_state=random_state)
        model = LinearRegression()
        model.fit(X_train, y_train)
        self.model = model
        preds = model.predict(X_test)
        results = {
            'model': model,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'r2': r2_score(y_test, preds),
            'mse': mean_squared_error(y_test, preds),
            'rmse': mean_squared_error(y_test, preds, squared=False),
            'mae': mean_absolute_error(y_test, preds)
        }
        logger.info(f"Model trained: R2={results['r2']:.4f}, RMSE={results['rmse']:.4f}")
        return results

    def evaluate_model(self, X_test: pd.DataFrame = None, y_test: pd.Series = None):
        if self.model is None:
            raise ValueError('Model not trained')

        if X_test is None or y_test is None:
            X = self.prepare_features()
            X_train, X_test, y_train, y_test = self.split_data(X)

        preds = self.model.predict(X_test)
        return {
            'r2': r2_score(y_test, preds),
            'mse': mean_squared_error(y_test, preds),
            'rmse': mean_squared_error(y_test, preds, squared=False),
            'mae': mean_absolute_error(y_test, preds)
        }

    def plot_predictions(self, save_path: str | Path = None):
        import matplotlib.pyplot as plt
        X = self.prepare_features()
        X_train, X_test, y_train, y_test = self.split_data(X)
        preds = self.model.predict(X_test)

        plt.figure(figsize=Config.FIGURE_SIZE)
        plt.scatter(y_test, preds, alpha=0.6)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Actual vs Predicted Sentiment Score')
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=Config.DPI)
            plt.close()
            return save_path
        return plt.gcf()

    def plot_feature_importance(self, top_n: int = 10, save_path: str | Path = None):
        import matplotlib.pyplot as plt
        if self.model is None or self.feature_columns is None:
            raise ValueError('Model not trained or features not prepared')

        coefs = pd.Series(self.model.coef_, index=self.feature_columns)
        coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
        coefs = coefs.head(top_n)

        plt.figure(figsize=Config.FIGURE_SIZE)
        coefs.plot(kind='barh')
        plt.title('Feature importance (linear coeffs)')
        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=Config.DPI)
            plt.close()
            return save_path
        return plt.gcf()

    def save_model_results(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if self.model is None:
            raise ValueError('Model not trained')

        # simple textual report
        report = []
        report.append('Regression model results')
        res = self.train_model()
        report.append(f"R2: {res['r2']:.4f}")
        report.append(f"MSE: {res['mse']:.4f}")
        report.append(f"Model path: (not saved)")

        Path(path).write_text('\n'.join(report))
        logger.info(f"Saved model results to {path}")
        return path
