"""
preprocess.py
Tasks 01-03: Load data, tokenize, handle OOV words
"""

import nltk
from collections import Counter

# Download required NLTK data
nltk.download('punkt', quiet=True)


# ─── Task 01 & 02: Load and Tokenize ────────────────────────────────────────

def load_data(filepath: str) -> str:
    """Load raw text data from file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def split_to_sentences(data: str) -> list:
    """Split raw data string into individual sentences on newlines."""
    sentences = data.split('\n')
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def tokenize_sentence(sentence: str) -> list:
    """Tokenize a single sentence and convert to lowercase."""
    tokens = nltk.word_tokenize(sentence)
    tokens = [t.lower() for t in tokens]
    return tokens


def tokenize_sentences(sentences: list) -> list:
    """Tokenize all sentences."""
    tokenized = []
    for sentence in sentences:
        tokens = tokenize_sentence(sentence)
        if tokens:
            tokenized.append(tokens)
    return tokenized


def tokenize_data(data: str) -> list:
    """Full pipeline: raw string -> list of tokenized sentences."""
    sentences = split_to_sentences(data)
    return tokenize_sentences(sentences)


def train_test_split(tokenized_sentences: list, split_ratio: float = 0.8) -> tuple:
    """Split tokenized sentences into train and test sets."""
    split_idx = int(len(tokenized_sentences) * split_ratio)
    train = tokenized_sentences[:split_idx]
    test = tokenized_sentences[split_idx:]
    return train, test


# ─── Task 03: OOV / Unknown Words ───────────────────────────────────────────

def count_words(tokenized_sentences: list) -> dict:
    """Count frequency of each token across all sentences."""
    counts = Counter()
    for sentence in tokenized_sentences:
        for token in sentence:
            counts[token] += 1
    return dict(counts)


def get_words_with_nfreq(tokenized_sentences: list, threshold: int) -> set:
    """Return set of words that appear at least `threshold` times (closed vocabulary)."""
    counts = count_words(tokenized_sentences)
    vocabulary = set(word for word, freq in counts.items() if freq >= threshold)
    return vocabulary


def replace_oov_with_unk(tokenized_sentences: list, vocabulary: set, unknown_token: str = '<unk>') -> list:
    """Replace tokens not in vocabulary with the unknown token."""
    replaced = []
    for sentence in tokenized_sentences:
        new_sentence = [token if token in vocabulary else unknown_token for token in sentence]
        replaced.append(new_sentence)
    return replaced


def preprocess_data(train_data: list, test_data: list, threshold: int) -> tuple:
    """
    Full preprocessing pipeline:
    1. Find closed vocabulary from training data
    2. Replace OOV tokens in both train and test with <unk>
    Returns: (train_replaced, test_replaced, vocabulary)
    """
    vocabulary = get_words_with_nfreq(train_data, threshold)
    vocabulary.add('<unk>')

    train_replaced = replace_oov_with_unk(train_data, vocabulary)
    test_replaced = replace_oov_with_unk(test_data, vocabulary)

    return train_replaced, test_replaced, vocabulary
