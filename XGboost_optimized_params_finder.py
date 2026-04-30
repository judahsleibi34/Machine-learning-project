import pandas as pd
import numpy as np
import re
import os
import gc
import time
import json
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils import resample
from scipy.sparse import hstack
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import HyperbandPruner

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────
# CONFIG
# Tune SAMPLE_SIZE to a large enough value so
# Optuna sees the same data distribution as the
# real training run (which uses ~911K/class).
# 200K/class is a good tradeoff: representative
# but fast enough for 60 trials.
# ─────────────────────────────────────────────
N_TRIALS      = 60
EARLY_STOP    = 50
BOOST_ROUNDS  = 1200
SAMPLE_SIZE   = 200_000
FREQ_THRESHOLD = 1000
RANDOM_STATE  = 42
OUTPUT_DIR    = 'optuna_results'
MAX_DEPTH_CAP = 7

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_style("whitegrid")


def tokenize_text(text):
    tokens = re.findall(r'[\w\u0600-\u06FF]+', str(text))
    return [t for t in tokens if len(t) >= 2]


def preprocess_arabic_text(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[أإآ]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'[\u064B-\u0652\u0670\u0640]', '', text)
    return text.strip()


def load_and_prepare_data():
    """
    Mirrors exactly what train_xgboost_classifier.py does:
      1. Chunk-load the shuffled CSV
      2. Extract words
      3. Apply FREQ_THRESHOLD (cap each word-label pair at 1000)
      4. Balance to Arabizi class size
    Then sub-samples to SAMPLE_SIZE/class for speed.
    """
    CHUNK_SIZE   = 100_000
    chunk_files  = []
    skipped_rows = 0
    temp_dir     = 'temp_tune_chunks'
    os.makedirs(temp_dir, exist_ok=True)

    print(f"Loading dataset in chunks (FREQ_THRESHOLD={FREQ_THRESHOLD}) ...")
    t0 = time.time()

    for i, chunk in enumerate(pd.read_csv('combined_dataset_shuffled.csv', chunksize=CHUNK_SIZE)):
        chunk['processed_text'] = chunk['text'].apply(preprocess_arabic_text)
        word_data = []
        for text, a, e, z in zip(chunk['processed_text'],
                                  chunk['is_arabic'], chunk['is_english'], chunk['is_arabizi']):
            flags = [a, e, z]
            if sum(flags) != 1:
                skipped_rows += 1
                continue
            label = int(np.argmax(flags))
            for word in tokenize_text(text):
                word_data.append((word, label))

        chunk_df   = pd.DataFrame(word_data, columns=['word', 'label'])
        chunk_file = f'{temp_dir}/chunk_{i}.parquet'
        chunk_df.to_parquet(chunk_file, index=False)
        chunk_files.append(chunk_file)
        del chunk_df, word_data, chunk

    print(f"  Chunks done: {len(chunk_files)}  |  Skipped rows: {skipped_rows:,}")

    word_df      = pd.concat([pd.read_parquet(f) for f in chunk_files]).reset_index(drop=True)
    for f in chunk_files:
        os.remove(f)
    os.rmdir(temp_dir)

    print(f"  Total tokens before capping: {len(word_df):,}")

    word_df = (
        word_df
        .groupby(['word', 'label'], sort=False)
        .head(FREQ_THRESHOLD)
        .reset_index(drop=True)
    )
    print(f"  After freq capping:          {len(word_df):,}")

    arabic_words  = word_df[word_df['label'] == 0]
    english_words = word_df[word_df['label'] == 1]
    arabizi_words = word_df[word_df['label'] == 2]
    target_size   = len(arabizi_words)

    arabic_balanced  = resample(arabic_words,  n_samples=target_size, replace=True,  random_state=RANDOM_STATE)
    english_balanced = resample(english_words, n_samples=target_size, replace=False, random_state=RANDOM_STATE)
    word_df = pd.concat([arabic_balanced, english_balanced, arabizi_words])
    word_df = word_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"  After balancing:             {len(word_df):,}  ({target_size:,}/class)")

    per_class_sample = min(SAMPLE_SIZE, target_size)
    word_df = (
        word_df.groupby('label', group_keys=False)
               .apply(lambda g: g.sample(n=per_class_sample, random_state=RANDOM_STATE))
               .reset_index(drop=True)
    )
    print(f"  Optuna sub-sample:           {len(word_df):,}  ({per_class_sample:,}/class)")
    print(f"  Load time: {time.time()-t0:.1f}s")
    gc.collect()
    return word_df


def make_objective(X_tr, y_tr, X_val, y_val):
    _tfidf_cache = {}

    def objective(trial):
        word_max_features = trial.suggest_int('word_max_features', 12_000, 40_000, step=2_000)
        word_ngram_max    = trial.suggest_int('word_ngram_max',    1,      3)
        char_max_features = trial.suggest_int('char_max_features', 8_000,  24_000, step=2_000)
        char_ngram_min    = trial.suggest_int('char_ngram_min',    2,      3)
        char_ngram_max    = trial.suggest_int('char_ngram_max',    4,      7)
        sublinear_tf      = trial.suggest_categorical('sublinear_tf', [True, False])

        if char_ngram_min > char_ngram_max:
            raise optuna.TrialPruned()

        tfidf_key = (word_max_features, word_ngram_max,
                     char_max_features, char_ngram_min, char_ngram_max,
                     sublinear_tf)

        if tfidf_key not in _tfidf_cache:
            word_vec = TfidfVectorizer(
                max_features=word_max_features,
                ngram_range=(1, word_ngram_max),
                analyzer='word',
                min_df=1, max_df=0.98,
                sublinear_tf=sublinear_tf,
                lowercase=False,
                strip_accents='unicode',
            )
            char_vec = TfidfVectorizer(
                max_features=char_max_features,
                ngram_range=(char_ngram_min, char_ngram_max),
                analyzer='char',
                min_df=1, max_df=0.98,
                sublinear_tf=sublinear_tf,
                lowercase=False,
                strip_accents='unicode',
            )
            Xtr = hstack([word_vec.fit_transform(X_tr), char_vec.fit_transform(X_tr)])
            Xvl = hstack([word_vec.transform(X_val),    char_vec.transform(X_val)])

            counts   = np.bincount(y_tr)
            cw       = len(y_tr) / (3 * counts)
            sample_w = np.array([cw[l] for l in y_tr])

            dtrain = xgb.DMatrix(Xtr, label=y_tr, weight=sample_w)
            dval   = xgb.DMatrix(Xvl, label=y_val)
            _tfidf_cache[tfidf_key] = (dtrain, dval, int(Xtr.shape[1]))
            del word_vec, char_vec, Xtr, Xvl
            gc.collect()

        dtrain, dval, n_feat = _tfidf_cache[tfidf_key]

        params = {
            'objective':         'multi:softprob',
            'num_class':         3,
            'eval_metric':       'mlogloss',
            'tree_method':       'hist',
            'device':            'cuda',
            'verbosity':         0,
            'seed':              RANDOM_STATE,
            'eta':               trial.suggest_float('eta',               0.01,  0.15, log=True),
            'max_depth':         trial.suggest_int  ('max_depth',         4,     MAX_DEPTH_CAP),
            'min_child_weight':  trial.suggest_int  ('min_child_weight',  1,     30),
            'subsample':         trial.suggest_float('subsample',         0.5,   1.0),
            'colsample_bytree':  trial.suggest_float('colsample_bytree',  0.3,   1.0),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.3,   1.0),
            'lambda':            trial.suggest_float('lambda',            1e-3,  10.0, log=True),
            'alpha':             trial.suggest_float('alpha',             1e-3,  10.0, log=True),
            'gamma':             trial.suggest_float('gamma',             0.0,   5.0),
            'max_delta_step':    trial.suggest_int  ('max_delta_step',    0,     10),
        }

        evals_result = {}
        model = xgb.train(
            params,
            dtrain,
            num_boost_round       = BOOST_ROUNDS,
            evals                 = [(dtrain, 'train'), (dval, 'val')],
            early_stopping_rounds = EARLY_STOP,
            verbose_eval          = False,
            evals_result          = evals_result,
            callbacks             = [optuna.integration.XGBoostPruningCallback(trial, 'val-mlogloss')],
        )

        y_pred     = model.predict(dval)
        y_pred_cls = np.argmax(y_pred, axis=1)
        macro_f1   = f1_score(y_val, y_pred_cls, average='macro')

        trial.set_user_attr('accuracy',       float(accuracy_score(y_val, y_pred_cls)))
        trial.set_user_attr('best_iteration', model.best_iteration)
        trial.set_user_attr('n_features',     n_feat)

        del model, y_pred, y_pred_cls
        gc.collect()
        return macro_f1

    return objective


def plot_results(study):
    df        = study.trials_dataframe(attrs=('number', 'value', 'params', 'user_attrs', 'state'))
    completed = df[df['state'] == 'COMPLETE'].copy()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(completed['number'], completed['value'], 'o-', alpha=0.5, color='#4ECDC4', label='Trial F1')
    ax.plot(completed['number'], completed['value'].cummax(), '--', color='#FF6B6B', linewidth=2, label='Best so far')
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('Macro F1 (val)')
    ax.set_title('Optuna Optimization History', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/optuna_history.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    try:
        importances = optuna.importance.get_param_importances(study)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=list(importances.values()), y=list(importances.keys()), palette='viridis', ax=ax)
        ax.set_title('Hyperparameter Importances', fontweight='bold')
        ax.set_xlabel('Importance')
        plt.tight_layout()
        fig.savefig(f'{OUTPUT_DIR}/param_importances.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print(f"  Param importances skipped: {e}")

    if 'user_attrs_accuracy' in completed.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(completed['value'], completed['user_attrs_accuracy'],
                        c=completed['number'], cmap='plasma', alpha=0.7, s=40)
        plt.colorbar(sc, ax=ax, label='Trial #')
        ax.set_xlabel('Macro F1')
        ax.set_ylabel('Accuracy')
        ax.set_title('F1 vs Accuracy across Trials', fontweight='bold')
        plt.tight_layout()
        fig.savefig(f'{OUTPUT_DIR}/f1_vs_accuracy.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    print(f"  Plots saved to '{OUTPUT_DIR}/'")


def save_config(study, best_n_rounds):
    p  = study.best_params
    bp = study.best_trial

    xgb_params = {
        'objective':         'multi:softprob',
        'num_class':         3,
        'eval_metric':       'mlogloss',
        'tree_method':       'hist',
        'device':            'cuda',
        'verbosity':         0,
        'seed':              RANDOM_STATE,
        'eta':               p['eta'],
        'max_depth':         p['max_depth'],
        'min_child_weight':  p['min_child_weight'],
        'subsample':         p['subsample'],
        'colsample_bytree':  p['colsample_bytree'],
        'colsample_bylevel': p['colsample_bylevel'],
        'lambda':            p['lambda'],
        'alpha':             p['alpha'],
        'gamma':             p['gamma'],
        'max_delta_step':    p['max_delta_step'],
    }

    tfidf_params = {
        'word_max_features': p['word_max_features'],
        'word_ngram_range':  [1, p['word_ngram_max']],
        'char_max_features': p['char_max_features'],
        'char_ngram_range':  [p['char_ngram_min'], p['char_ngram_max']],
        'sublinear_tf':      p['sublinear_tf'],
    }

    config_text = f'''XGboost_params = {{
    "objective":        "multi:softprob",
    "num_class":        3,
    "eval_metric":      "mlogloss",
    "tree_method":      "hist",
    "device":           "cpu",
    "verbosity":        0,
    "seed":             42,
    "eta":              0.1,
    "max_depth":        6,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "lambda":           1.0,
    "alpha":            0.0,
}}

XGboost_params_fine_tunned = {json.dumps(xgb_params, indent=4)}

TfIdf_params_fine_tunned = {json.dumps(tfidf_params, indent=4)}

BEST_N_ROUNDS = {best_n_rounds}
'''

    with open('config.py', 'w', encoding='utf-8') as f:
        f.write(config_text)
    print("  config.py updated")

    with open(f'{OUTPUT_DIR}/best_params.json', 'w') as f:
        json.dump({'xgb': xgb_params, 'tfidf': tfidf_params,
                   'best_n_rounds': best_n_rounds,
                   'val_macro_f1': bp.value}, f, indent=2)
    print(f"  best_params.json saved to '{OUTPUT_DIR}/'")


def main():
    t0 = time.time()
    print("=" * 60)
    print("OPTUNA XGBoost HYPERPARAMETER SEARCH")
    print(f"  Trials:        {N_TRIALS}")
    print(f"  Sample/class:  {SAMPLE_SIZE:,}")
    print(f"  Freq threshold:{FREQ_THRESHOLD}")
    print(f"  Max rounds:    {BOOST_ROUNDS}")
    print(f"  Max depth cap: {MAX_DEPTH_CAP}")
    print("=" * 60)

    word_df = load_and_prepare_data()
    X = word_df['word'].values
    y = word_df['label'].values

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain: {len(X_tr):,}  |  Val: {len(X_val):,}")

    study = optuna.create_study(
        direction  = 'maximize',
        sampler    = TPESampler(seed=RANDOM_STATE, multivariate=True, n_startup_trials=15),
        pruner     = HyperbandPruner(min_resource=30, max_resource=BOOST_ROUNDS, reduction_factor=3),
        study_name = 'xgboost_language_classifier',
    )

    print(f"\nRunning {N_TRIALS} Optuna trials ...")
    study.optimize(
        make_objective(X_tr, y_tr, X_val, y_val),
        n_trials          = N_TRIALS,
        show_progress_bar = True,
        gc_after_trial    = True,
    )

    best = study.best_trial
    print("\n" + "=" * 60)
    print("BEST TRIAL")
    print("=" * 60)
    print(f"  Trial #        : {best.number}")
    print(f"  Val Macro F1   : {best.value:.4f}")
    print(f"  Val Accuracy   : {best.user_attrs.get('accuracy', 'N/A'):.4f}")
    print(f"  Best iteration : {best.user_attrs.get('best_iteration', 'N/A')}")
    print(f"  Num features   : {best.user_attrs.get('n_features', 'N/A'):,}")
    print("\n  Best hyperparameters:")
    for k, v in best.params.items():
        print(f"    {k:<25} = {v}")

    print("\nGenerating plots ...")
    plot_results(study)

    best_n_rounds = best.user_attrs.get('best_iteration', BOOST_ROUNDS)
    print("\nSaving config ...")
    save_config(study, best_n_rounds)

    print(f"\nTotal tuning time: {(time.time()-t0)/60:.1f} min")
    print("=" * 60)
    print(f"  1. config.py updated with best params")
    print(f"  2. TfIdf_params_fine_tunned includes optimized vectorizer settings")
    print(f"  3. BEST_N_ROUNDS = {best_n_rounds} — use as num_boost_round in training")
    print("=" * 60)


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()