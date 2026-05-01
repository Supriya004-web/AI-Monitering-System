# nlp_analyzer.py — TF-IDF + Cosine Similarity relevance checker

import re
import math
import string
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data on first run
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, strip stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def compute_relevance(study_topic: str, window_title: str) -> float:
    """
    Returns a cosine similarity score (0.0–1.0) between the study topic
    and the current window/tab title.
    A higher score means the content is more relevant to the study topic.
    """
    topic_clean = clean_text(study_topic)
    title_clean = clean_text(window_title)

    if not topic_clean or not title_clean:
        return 0.0

    # Expand study topic with related keywords (simple heuristic expansion)
    expanded_topic = expand_topic(study_topic)
    topic_clean = clean_text(expanded_topic)

    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([topic_clean, title_clean])
        score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(score)
    except Exception:
        # Fallback: keyword overlap ratio
        return keyword_overlap(study_topic, window_title)


def keyword_overlap(topic: str, title: str) -> float:
    """Simple fallback — fraction of topic words found in title."""
    topic_words = set(clean_text(topic).split())
    title_words = set(clean_text(title).split())
    if not topic_words:
        return 0.0
    overlap = topic_words & title_words
    return len(overlap) / len(topic_words)


def expand_topic(topic: str) -> str:
    """
    Expand a study topic with common related keywords.
    This improves matching for short topic names like 'Python' or 'Physics'.
    """
    expansions = {
        "python": "python programming coding scripting django flask pandas numpy",
        "java": "java programming object oriented spring maven gradle",
        "javascript": "javascript js typescript react nodejs frontend web development",
        "web development": "html css javascript react nodejs frontend backend website",
        "machine learning": "machine learning neural network deep learning AI model training",
        "data science": "data science statistics analysis visualization pandas numpy",
        "physics": "physics mechanics thermodynamics electromagnetism quantum",
        "mathematics": "mathematics algebra calculus geometry trigonometry equations",
        "chemistry": "chemistry organic inorganic reaction elements periodic table",
        "biology": "biology cell genetics evolution anatomy physiology",
        "history": "history civilization war politics empire ancient medieval",
        "psychology": "psychology behavior cognitive emotion mental health therapy",
        "economics": "economics microeconomics macroeconomics finance market supply demand",
        "literature": "literature novel poetry prose author fiction story",
        "database": "database sql mysql postgresql nosql mongodb query",
        "networking": "networking tcp ip protocol router switch firewall",
        "cybersecurity": "cybersecurity hacking encryption firewall vulnerability",
        "cloud": "cloud computing aws azure gcp docker kubernetes devops",
    }

    topic_lower = topic.lower().strip()
    for key, value in expansions.items():
        if key in topic_lower:
            return f"{topic} {value}"
    return topic


# ─────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        ("Python Programming", "Python Tutorial - Variables and Loops - YouTube"),
        ("Python Programming", "Instagram - Explore"),
        ("Machine Learning", "Neural Networks Explained - Towards Data Science"),
        ("History", "Ancient Rome: Rise and Fall of the Empire"),
        ("History", "Netflix - Squid Game Season 3"),
    ]
    for topic, title in tests:
        score = compute_relevance(topic, title)
        label = "✅ Relevant" if score > 0.15 else "❌ Not Relevant"
        print(f"{label} ({score:.3f}) | Topic: '{topic}' | Title: '{title}'")