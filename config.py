XGboost_params = {
    'objective': 'multi:softprob',
    'num_class': 3,
    'tree_method': 'hist',
    'device': 'cuda',
    'max_depth': 8,            
    'learning_rate': 0.08,     
    'subsample': 0.95,         
    'colsample_bytree': 0.95,  
    'reg_alpha': 0.05,        
    'reg_lambda': 0.8,         
    'min_child_weight': 5,    
    'gamma': 0.05,             
    'max_delta_step': 1,       
    'random_state': 42
}

XGboost_params_fine_tunned = {
    'objective': 'multi:softprob',
    'num_class': 3,
    'tree_method': 'hist',
    'device': 'cuda',

    'max_depth': 8,
    'learning_rate': 0.28105083271838444,
    'subsample': 0.7407717791641437,
    'colsample_bytree': 0.68308417101794,

    'min_child_weight': 8,
    'gamma': 0.10386549321685289,
    'reg_alpha': 0.19627348382035315,
    'reg_lambda': 0.4903906914157351,

    'max_delta_step': 1,
    'random_state': 42
}

SVM_params = {
    'C': 1.0,                    # Regularization parameter (lower = more regularization)
    'max_iter': 2000,            # Maximum number of iterations
    'dual': False,               # Use primal optimization (recommended when n_samples > n_features)
    'class_weight': 'balanced',  # Automatically adjust weights for imbalanced classes
    'loss': 'squared_hinge',     # Loss function (squared_hinge is smoother)
    'penalty': 'l2',             # Regularization norm (l2 is default and usually works well)
    'tol': 1e-4,                 # Tolerance for stopping criterion
    'verbose': 1                 # Show training progress
}

# Optimization:
# Optimization completed in 798.81 seconds

# Best parameters: {'max_depth': 8, 'learning_rate': 0.28105083271838444, 'subsample': 0.7407717791641437, 'colsample_bytree': 0.68308417101794, 'min_child_weight': 8, 'gamma': 0.10386549321685289, 'reg_alpha': 0.19627348382035315, 'reg_lambda': 0.4903906914157351}
# Best accuracy: 0.9475339681591011

XGboost_params_tunned= {}