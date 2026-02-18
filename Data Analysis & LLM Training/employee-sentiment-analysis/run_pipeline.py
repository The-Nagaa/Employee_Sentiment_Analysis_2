"""Run the main pipeline outside the notebook for CI / automation.

- Loads sample data
- Labels sentiment (TextBlob fallback)
- Calculates monthly scores
- Saves labeled data and monthly scores
"""
import logging
from src.data_loader import DataLoader
from src.sentiment_analyzer import label_sentiment
from src.scoring import SentimentScorer
from src.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def polarity_to_label(p):
    if p > 0.1:
        return 'Positive'
    elif p < -0.1:
        return 'Negative'
    return 'Neutral'


def main():
    logger.info('Starting pipeline')

    loader = DataLoader(str(Config.SAMPLE_DATA_DIR / 'sample_test.csv'))
    df = loader.load_data()
    df = loader.preprocess_data()

    # ensure message column
    if 'message' not in df.columns and 'comment' in df.columns:
        df = df.rename(columns={'comment': 'message'})

    df['polarity'] = df['message'].astype(str).apply(label_sentiment)
    df['sentiment'] = df['polarity'].apply(polarity_to_label)
    df['sentiment_confidence'] = df['polarity'].abs()

    # save labeled data
    labeled_path = Config.LABELED_DATA_PATH
    df.to_csv(labeled_path, index=False)
    logger.info(f'Saved labeled data to {labeled_path}')

    # scoring
    scorer = SentimentScorer(df)
    monthly = scorer.calculate_monthly_scores()
    out_scores = Config.OUTPUT_DIR / 'monthly_scores.csv'
    scorer.save_scores(out_scores)
    logger.info(f'Saved monthly scores to {out_scores}')


if __name__ == '__main__':
    main()
