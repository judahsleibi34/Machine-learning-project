XGboost_params = {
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
}

# XGboost_params_fine_tunned = {
#     "objective": "multi:softprob",
#     "num_class": 3,
#     "eval_metric": "mlogloss",
#     "tree_method": "hist",
#     "device": "cuda",
#     "verbosity": 0,
#     "seed": 42,
#     "eta": 0.10440040750544663,
#     "max_depth": 6,
#     "min_child_weight": 22,
#     "subsample": 0.5102922471479012,
#     "colsample_bytree": 0.978936896513396,
#     "colsample_bylevel": 0.8827098485602951,
#     "lambda": 0.0070689749506246055,
#     "alpha": 0.005337032762603957,
#     "gamma": 0.9170225492671691,
#     "max_delta_step": 3
# }

# TfIdf_params_fine_tunned = {
#     "word_max_features": 22000,
#     "word_ngram_range": [
#         1,
#         3
#     ],
#     "char_max_features": 20000,
#     "char_ngram_range": [
#         3,
#         4
#     ],
#     "sublinear_tf": true
# }

# BEST_N_ROUNDS = 1199

XGboost_params_fine_tunned = {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "device": "cuda",
    "verbosity": 0,
    "seed": 42,
    "eta": 0.10440040750544663,
    "max_depth": 6,
    "min_child_weight": 22,
    "subsample": 0.5102922471479012,
    "colsample_bytree": 0.978936896513396,
    "colsample_bylevel": 0.8827098485602951,
    "lambda": 0.0070689749506246055,
    "alpha": 0.005337032762603957,
    "gamma": 0.9170225492671691,
    "max_delta_step": 3
}

TfIdf_params_fine_tunned = {
    "word_max_features": 22000,
    "word_ngram_range": (1, 3),
    "char_max_features": 20000,
    "char_ngram_range": (3, 4),
    "sublinear_tf": True
}

BEST_N_ROUNDS = 1199