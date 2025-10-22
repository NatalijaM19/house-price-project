
import pandas as pd
import numpy as np
import joblib

print(" PONOVO GENERIŠEM PREDIKCIJE...")
print("=" * 40)

try:
    
    print("1. Učitavam model...")
    model_data = joblib.load('house_best_model.joblib')
    model, numeric_feats, categorical_feats, meta = model_data
    print(f"    Model: {meta['best_model']}")
    
    
    print("2. Učitavam test podatke...")
    test_data = pd.read_csv('test.csv')
    print(f"    Test podaci: {test_data.shape}")
    
    
    print("3. Proveravam feature...")
    print(f"   Numerički: {len(numeric_feats)}")
    print(f"   Kategorijski: {len(categorical_feats)}")
    
   
    for feature in numeric_feats + categorical_feats:
        if feature not in test_data.columns:
            test_data[feature] = 0
            print(f"     Dodat: {feature}")
    
    
    X_test = test_data[numeric_feats + categorical_feats]
    X_test = X_test.fillna(0)
    print(f"    Podaci za predikciju: {X_test.shape}")
    
    
    print("4. Pravim predikcije...")
    predictions = model.predict(X_test)
    
    
    if meta.get('target_transform') == 'log1p':
        predictions = np.expm1(predictions)
        print("    Konvertovano iz log forme")
    
    print(f"    Broj predikcija: {len(predictions)}")
    print(f"    Opseg cena: ${predictions.min():,.0f} - ${predictions.max():,.0f}")
    
    
    print("5. Čuvam predikcije...")
    result_df = pd.DataFrame({
        'Id': test_data['Id'],
        'SalePrice': predictions
    })
    
    result_df.to_csv('house_predictions.csv', index=False)
    print("    Sačuvano u house_predictions.csv")
    
    
    print("\n FINALNI REZULTATI:")
    print(result_df.head(10))
    print(f"\n STATISTIKA:")
    print(f"   Ukupno kuća: {len(result_df)}")
    print(f"   Najniža cena: ${result_df['SalePrice'].min():,.0f}")
    print(f"   Najviša cena: ${result_df['SalePrice'].max():,.0f}")
    print(f"   Prosečna cena: ${result_df['SalePrice'].mean():,.0f}")
    
except Exception as e:
    print(f" GREŠKA: {e}")
    import traceback
    traceback.print_exc()