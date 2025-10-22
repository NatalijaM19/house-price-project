
import argparse, json, joblib, os, random
import pandas as pd, numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from datetime import datetime, timezone

def make_json_serializable(o):
    """Konvertuje numpy tipove u Python tipove za JSON"""
    if isinstance(o, dict):
        return {k: make_json_serializable(v) for k, v in o.items()}
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return o

def build_preprocessor(numeric_feats, categorical_feats):
    """Pravi preprocessing pipeline"""
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numeric_feats),
        ('cat', cat_pipeline, categorical_feats)
    ], remainder='drop')
    
    return preprocessor

def main(args):
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    
    print('HOUSE PRICE MODEL TRAINING')
    print('=============================')
    
    
    print('Loading', args.train)
    df = pd.read_csv(args.train)
    
   
    y = np.log1p(df['SalePrice'])
    
   
    numeric_feats = [
        "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", 
        "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "GrLivArea", "GarageCars", 
        "GarageArea", "WoodDeckSF", "OpenPorchSF"
    ]
    
    categorical_feats = [
        "MSZoning", "Neighborhood", "BldgType", "HouseStyle", 
        "ExterQual", "KitchenQual", "GarageType"
    ]
    
    print(f" Using {len(numeric_feats)} numeric and {len(categorical_feats)} categorical features")
    
    
    preprocessor = build_preprocessor(numeric_feats, categorical_feats)
    X = df[numeric_feats + categorical_feats]
    
   
    cv = KFold(n_splits=args.n_splits, shuffle=True, random_state=RANDOM_STATE)
    
   
    base_models = {
        'Ridge': Ridge(),
        'RandomForest': RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'GradientBoosting': GradientBoostingRegressor(random_state=RANDOM_STATE)
    }
    
    
    param_spaces = {
        'Ridge': {
            'model__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        },
        'RandomForest': {
            'model__n_estimators': [100, 200, 400],
            'model__max_depth': [10, 20, None],
            'model__max_features': ['sqrt', 'log2', 0.2]
        },
        'GradientBoosting': {
            'model__n_estimators': [100, 200, 400],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__max_depth': [3, 4, 6],
            'model__subsample': [0.8, 1.0]
        }
    }
    
    results = {}
    best_estimators = {}
    best_params_summary = {}
    
    
    for name, base_model in base_models.items():
        print(f"\n=== Searching hyperparams for {name} ===")
        pipe = Pipeline([('pre', preprocessor), ('model', base_model)])
        
        rs = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_spaces[name],
            n_iter=6,
            scoring='neg_root_mean_squared_error',
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            refit=True
        )
        
        rs.fit(X, y)
        print(f"Best params for {name}: {rs.best_params_}")
        best_params_summary[name] = make_json_serializable(rs.best_params_)
        
        best_pipe = rs.best_estimator_
        cv_scores = -cross_val_score(best_pipe, X, y, scoring='neg_root_mean_squared_error', cv=cv, n_jobs=-1)
        mean_rmse = float(cv_scores.mean())
        std_rmse = float(cv_scores.std())
        
        print(f"{name} CV RMSE (best) = {mean_rmse:.5f} ± {std_rmse:.5f}")
        results[name] = (mean_rmse, std_rmse)
        best_estimators[name] = best_pipe
    
    
    best_name = min(results.keys(), key=lambda k: results[k][0])
    print(f'\n Best baseline model: {best_name}')
    best_pipe = best_estimators[best_name]
    
   
    print('Fitting best model on full training set...')
    best_pipe.fit(X, y)
    
   
    model_file = args.out_model if args.out_model.endswith('.joblib') else args.out_model + '.joblib'
    
    meta = {
        'created': datetime.now(timezone.utc).isoformat(),
        'model_file': model_file,
        'numeric_feats': numeric_feats,
        'categorical_feats': categorical_feats,
        'target_transform': 'log1p',
        'best_model': best_name,
        'best_params': best_params_summary,
        'cv_results': {k: make_json_serializable(v) for k, v in results.items()}
    }
    
    joblib.dump((best_pipe, numeric_feats, categorical_feats, meta), model_file, compress=3)
    
    with open(args.meta, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    print('Saved model to', model_file)
    print('Saved metadata to', args.meta)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train house price prediction model')
    p.add_argument('--train', default='train.csv', help='Path to train.csv')
    p.add_argument('--out-model', default='house_model.joblib', help='Output model filename')
    p.add_argument('--meta', default='house_meta.json', help='Output metadata JSON')
    p.add_argument('--n-splits', type=int, default=3, help='Number of CV folds')
    args = p.parse_args()
    main(args)