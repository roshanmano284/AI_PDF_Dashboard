from collections import Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text):
    """Clean extracted PDF text."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_statistics(text):
    """Return basic text statistics."""
    text = clean_text(text)

    words = text.split()

    stats = {
        "Total Words": len(words),
        "Characters": len(text),
        "Sentences": text.count(".") + text.count("?") + text.count("!"),
        "Reading Time (min)": round(len(words) / 200, 2),
    }

    return stats


def get_top_words(text, top_n=20):
    """Return most frequent words."""
    text = clean_text(text)

    words = text.split()

    stopwords = {
        "the","is","a","an","and","or","to","of","for","in","on",
        "at","by","with","this","that","it","as","are","be","was",
        "were","from","has","have","had","will","shall","can"
    }

    words = [
        word
        for word in words
        if word not in stopwords and len(word) > 2
    ]

    counter = Counter(words)

    return counter.most_common(top_n)


def extract_keywords(text, top_n=15):
    """Extract keywords using TF-IDF."""

    text = clean_text(text)

    if len(text.strip()) == 0:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=1000
    )

    tfidf = vectorizer.fit_transform([text])

    scores = tfidf.toarray()[0]

    words = vectorizer.get_feature_names_out()

    keyword_scores = list(zip(words, scores))

    keyword_scores = sorted(
        keyword_scores,
        key=lambda x: x[1],
        reverse=True
    )

    return keyword_scores[:top_n]