"""
app.py
Flask backend — builds n-gram models at startup, serves REST API.
"""

import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from flask import Flask, request, jsonify
from flask_cors import CORS

from backend.preprocess import (
    load_data, tokenize_data, train_test_split, preprocess_data,
    tokenize_sentence, replace_oov_with_unk
)
from backend.ngram_model import count_ngrams, build_context_index, estimate_probabilities
from backend.perplexity import calculate_perplexity
from backend.autocomplete import get_suggestions

app = Flask(__name__)
CORS(app)

MODEL = {
    'vocabulary':       None,
    'ngram_counts_list': [],   # [(ctx_counts, word_counts), ...] for n=1..6
    'context_indexes':  [],    # [index_for_word_counts, ...] — fast lookup
    'ready':            False,
    'stats':            {}
}

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'en_US.blogs.txt')
THRESHOLD = 2
K         = 1.0
MAX_N     = 6


def build_model():
    print("Processing data...")
    raw = load_data(DATA_PATH)

    LINE_LIMIT = 35_000
    raw = '\n'.join(raw.split('\n')[:LINE_LIMIT])

    tokenized = tokenize_data(raw)
    train_raw, test_raw = train_test_split(tokenized, split_ratio=0.8)
    train_data, test_data, vocabulary = preprocess_data(train_raw, test_raw, THRESHOLD)

    all_counts = {0: {}}
    for n in range(1, MAX_N + 1):
        all_counts[n] = count_ngrams(train_data, n)

    ngram_counts_list = [(all_counts[n - 1], all_counts[n]) for n in range(1, MAX_N + 1)]

    context_indexes = [build_context_index(all_counts[n]) for n in range(1, MAX_N + 1)]

    vocab_size = len(vocabulary)
    perp_by_n  = {n: [] for n in range(1, MAX_N + 1)}
    sample     = [s for s in test_data if len(s) >= 2][:200]

    for sentence in sample:
        for i, (ctx, words) in enumerate(ngram_counts_list):
            n = i + 1
            try:
                p = calculate_perplexity(sentence, ctx, words, vocab_size, n, K)
                if math.isfinite(p):
                    perp_by_n[n].append(p)
            except Exception:
                pass

    avg_perplexity = {
        n: round(sum(v) / len(v), 2) if v else None
        for n, v in perp_by_n.items()
    }

    MODEL.update({
        'vocabulary':        vocabulary,
        'ngram_counts_list': ngram_counts_list,
        'context_indexes':   context_indexes,
        'ready':             True,
        'stats': {
            'vocabulary_size': len(vocabulary),
            'train_sentences': len(train_data),
            'test_sentences':  len(test_data),
            'avg_perplexity':  avg_perplexity,
            'threshold':       THRESHOLD,
            'k':               K,
            'max_n':           MAX_N
        }
    })
    print("✓ Model ready!")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.route('/status', methods=['GET'])
def status():
    return jsonify({'ready': MODEL['ready']})


@app.route('/metrics', methods=['GET'])
def metrics():
    if not MODEL['ready']:
        return jsonify({'error': 'Model not ready'}), 503
    s = MODEL['stats']
    return jsonify({
        'vocabulary_size': s['vocabulary_size'],
        'train_sentences': s['train_sentences'],
        'test_sentences':  s['test_sentences'],
        'threshold':       s['threshold'],
        'k':               s['k'],
        'max_n':           s['max_n'],
        'avg_perplexity':  {str(n): s['avg_perplexity'][n] for n in range(1, MAX_N + 1)}
    })


@app.route('/evaluate', methods=['POST'])
def evaluate():
    if not MODEL['ready']:
        return jsonify({'error': 'Model not ready'}), 503

    body  = request.get_json()
    text  = (body.get('text') or '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    tokens = tokenize_sentence(text)
    tokens = replace_oov_with_unk([tokens], MODEL['vocabulary'])[0]
    if not tokens:
        return jsonify({'error': 'No valid tokens after preprocessing'}), 400

    vocab_size = len(MODEL['vocabulary'])
    results    = {}
    for i, (ctx, words) in enumerate(MODEL['ngram_counts_list']):
        n = i + 1
        try:
            p = calculate_perplexity(tokens, ctx, words, vocab_size, n, K)
            results[str(n)] = round(p, 4) if math.isfinite(p) else None
        except Exception:
            results[str(n)] = None

    return jsonify({'tokens': tokens, 'perplexity_by_n': results})


@app.route('/suggest', methods=['POST'])
def suggest():
    if not MODEL['ready']:
        return jsonify({'error': 'Model not ready'}), 503

    body       = request.get_json()
    text       = (body.get('text') or '').strip()
    start_with = body.get('start_with') or None

    if not text:
        return jsonify({'suggestions': []})

    tokens = tokenize_sentence(text)
    tokens = replace_oov_with_unk([tokens], MODEL['vocabulary'])[0]

    suggestions = get_suggestions(
        previous_tokens  = tokens,
        ngram_counts_list= MODEL['ngram_counts_list'],
        vocabulary       = MODEL['vocabulary'],
        k                = K,
        start_with       = start_with,
        context_indexes  = MODEL['context_indexes']
    )
    return jsonify({'suggestions': suggestions, 'tokens': tokens})


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    build_model()
    app.run(debug=False, port=5000)
