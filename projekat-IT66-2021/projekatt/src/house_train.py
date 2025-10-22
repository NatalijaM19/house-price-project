# house_train.py 
import argparse, json, joblib, os, random
import pandas as pd, numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import scipy.stats as stats
from datetime import datetime, timezone

def make_json_serializable(o):
    
    if isinstance(o, dict):
        return {k: make_json_serializable(v) for k, v in o.items()}
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return o

def create_new_features(df):
    
    df = df.copy()
    
    
    df['TotalSF'] = df.get('TotalBsmtSF', 0) + df.get('1stFlrSF', 0) + df.get('2ndFlrSF', 0)
    df['TotalBath'] = df.get('FullBath', 0) + 0.5 * df.get('HalfBath', 0)
    df['Age'] = df.get('YrSold', 2025) - df.get('YearBuilt', 2000)
    df['IsRemodeled'] = (df.get('YearRemodAdd', 0) != df.get('YearBuilt', 0)).astype(int)
    df['OverallGrade'] = df.get('OverallQual', 5) * df.get('OverallCond', 5)
    
    return df

def build_preprocessor(numeric_feats, categorical_feats):
    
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

def calculate_metrics(y_true, y_pred):
    
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'Correlation': stats.pearsonr(y_true, y_pred)[0] if len(y_true) > 1 else 0
    }

def main(args):
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    
    print(' HOUSE PRICE MODEL TRAINING - ADVANCED')
    print('========================================')
    
    
    print(f' Loading {args.train}...')
    df = pd.read_csv(args.train)
    
   
    print(' Creating new features...')
    df = create_new_features(df)
    
   
    numeric_feats = [
        "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", 
        "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "GrLivArea", "GarageCars", 
        "GarageArea", "WoodDeckSF", "OpenPorchSF", "TotalSF", "TotalBath", "Age", "OverallGrade"
    ]
    
    categorical_feats = [
        "MSZoning", "Neighborhood", "BldgType", "HouseStyle", 
        "ExterQual", "KitchenQual", "GarageType", "IsRemodeled"
    ]
    
    
    numeric_feats = [f for f in numeric_feats if f in df.columns]
    categorical_feats = [f for f in categorical_feats if f in df.columns]
    
    print(f" Using {len(numeric_feats)} numeric and {len(categorical_feats)} categorical features")
    
    
    y = np.log1p(df['SalePrice'])  
    preprocessor = build_preprocessor(numeric_feats, categorical_feats)
    X = df[numeric_feats + categorical_feats]
    
    print(f' Training data: {X.shape}')
    
    
    cv = KFold(n_splits=args.n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    
    base_models = {
        'Ridge': Ridge(),
        'Lasso': Lasso(),
        'ElasticNet': ElasticNet(),
        'RandomForest': RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'GradientBoosting': GradientBoostingRegressor(random_state=RANDOM_STATE),
        'XGBoost': XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    }
    
    
    param_spaces = {
        'Ridge': {
            'model__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        },
        'Lasso': {
            'model__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        },
        'ElasticNet': {
            'model__alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
            'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        },
        'RandomForest': {
            'model__n_estimators': [100, 200, 400, 800],
            'model__max_depth': [10, 20, 30, None],
            'model__max_features': ['sqrt', 'log2', 0.2, 0.5],
            'model__min_samples_split': [2, 5, 10]
        },
        'GradientBoosting': {
            'model__n_estimators': [100, 200, 400, 800],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 4, 6, 8],
            'model__subsample': [0.8, 0.9, 1.0]
        },
        'XGBoost': {
            'model__n_estimators': [100, 200, 400, 800],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 4, 6, 8],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__colsample_bytree': [0.8, 0.9, 1.0]
        }
    }
    
    
    results = {}
    best_estimators = {}
    best_params_summary = {}
    feature_importances = {}
    
    for name, base_model in base_models.items():
        print(f'\n === Searching hyperparams for {name} ===')
        pipe = Pipeline([('pre', preprocessor), ('model', base_model)])
        
        rs = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_spaces[name],
            n_iter=8 if name in ['RandomForest', 'XGBoost'] else 6,
            scoring='neg_root_mean_squared_error',
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            refit=True
        )
        
        rs.fit(X, y)
        print(f' Best params for {name}: {rs.best_params_}')
        best_params_summary[name] = make_json_serializable(rs.best_params_)
        
        
        best_pipe = rs.best_estimator_
        cv_scores = -cross_val_score(best_pipe, X, y, 
                                   scoring='neg_root_mean_squared_error', cv=cv, n_jobs=-1)
        mean_rmse = float(cv_scores.mean())
        std_rmse = float(cv_scores.std())
        
        print(f' {name} CV RMSE = {mean_rmse:.5f} ± {std_rmse:.5f}')
        
        results[name] = {
            'mean_rmse': mean_rmse,
            'std_rmse': std_rmse,
            'cv_scores': cv_scores.tolist()
        }
        best_estimators[name] = best_pipe
        
      
        if hasattr(best_pipe.named_steps['model'], 'feature_importances_'):
            try:
                importances = best_pipe.named_steps['model'].feature_importances_
                feature_names = numeric_feats + list(best_pipe.named_steps['pre'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_feats))
                feature_importances[name] = dict(zip(feature_names[:len(importances)], importances.tolist()))
            except:
                feature_importances[name] = {}
    
    
    best_name = min(results.keys(), key=lambda k: results[k]['mean_rmse'])
    print(f'\n === BEST MODEL: {best_name} ===')
    print(f' RMSE: {results[best_name]["mean_rmse"]:.5f}')
    best_pipe = best_estimators[best_name]
    
    
    print(' Fitting best model on full training set...')
    best_pipe.fit(X, y)
    
    
    y_pred = best_pipe.predict(X)
    final_metrics = calculate_metrics(y, y_pred)
    print(f'Final training metrics:')
    for metric, value in final_metrics.items():
        print(f'   - {metric}: {value:.4f}')
    
    
    model_file = args.out_model if args.out_model.endswith('.joblib') else args.out_model + '.joblib'
    
    meta = {
        'created': datetime.now(timezone.utc).isoformat(),
        'model_file': model_file,
        'numeric_feats': numeric_feats,
        'categorical_feats': categorical_feats,
        'target_transform': 'log1p',
        'best_model': best_name,
        'best_params': best_params_summary,
        'cv_results': results,
        'final_metrics': final_metrics,
        'feature_importances': feature_importances.get(best_name, {}),
        'all_feature_importances': feature_importances
    }
    
    joblib.dump((best_pipe, numeric_feats, categorical_feats, meta), model_file, compress=3)
    
    with open(args.meta, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    print(f'Saved model to {model_file}')
    print(f'Saved metadata to {args.meta}')
    print('\n TRAINING COMPLETED SUCCESSFULLY!')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train advanced house price prediction model')
    p.add_argument('--train', default='train.csv', help='Path to train.csv')
    p.add_argument('--out-model', default='house_best_model.joblib', help='Output model filename')
    p.add_argument('--meta', default='house_meta.json', help='Output metadata JSON')
    p.add_argument('--n-splits', type=int, default=5, help='Number of CV folds')
    args = p.parse_args()
    main(args)