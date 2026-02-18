"""Sentiment labeling logic.

Provides a simple TextBlob-based fallback and a placeholder for transformer-based models.
"""
from textblob import TextBlob


def label_sentiment_textblob(text: str) -> float:
    """Return polarity in range [-1.0, 1.0] using TextBlob."""
    if not isinstance(text, str) or not text.strip():
        return 0.0
    return TextBlob(text).sentiment.polarity


def label_sentiment(text: str, method: str = "textblob") -> float:
    """Label a single text string and return numeric sentiment score.

    method: 'textblob' | 'transformers' (transformers placeholder)
    """
    if method == "textblob":
        return label_sentiment_textblob(text)
    # placeholder for transformer model
    raise NotImplementedError("Transformer-based sentiment not implemented in scaffold.")


# Minimal class wrappers so package imports are consistent with the class-based API
class SimpleSentimentAnalyzer:
    """Simple wrapper around TextBlob-based sentiment functions."""

    def __init__(self):
        pass

    def analyze_sentiment(self, text: str) -> dict:
        p = label_sentiment_textblob(text)
        if p > 0.1:
            label = 'Positive'
        elif p < -0.1:
            label = 'Negative'
        else:
            label = 'Neutral'
        return {
            'sentiment': label,
            'confidence': abs(p),
            'polarity': p
        }

    def label_dataframe(self, df, text_column: str = 'message', save_path: str | None = None):
        df_l = df.copy()
        df_l['polarity'] = df_l[text_column].astype(str).apply(label_sentiment_textblob)
        df_l['sentiment'] = df_l['polarity'].apply(lambda p: 'Positive' if p > 0.1 else ('Negative' if p < -0.1 else 'Neutral'))
        df_l['sentiment_confidence'] = df_l['polarity'].abs()
        if save_path:
            df_l.to_csv(save_path, index=False)
        return df_l


class SentimentAnalyzer(SimpleSentimentAnalyzer):
    """Placeholder SentimentAnalyzer class. In the full implementation this uses transformers.
    For the scaffold it delegates to the TextBlob-based analyzer."""

    def __init__(self, model_name: str = None, batch_size: int = 32, device: str = None):
        super().__init__()
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device

    # inherits analyze_sentiment and label_dataframe from SimpleSentimentAnalyzer

