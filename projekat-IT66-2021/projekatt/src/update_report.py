# update_report.py
import json
from fpdf import FPDF
from datetime import datetime

def update_report():
    print("Updating report with Kaggle results...")
    
    
    with open('house_meta.json', 'r') as f:
        meta = json.load(f)
    
    # Kaggle rezultati
    kaggle_score = 0.16533
    ranking = "Rank 3410/5000+ (Top 68%)"  
    total_competitors = "5000+"
    
   
    pdf = FPDF()
    pdf.add_page()
    
    
    pdf.set_font('Arial', 'B', 20)
    pdf.cell(0, 40, 'HOUSE PRICE PREDICTION', 0, 1, 'C')
    pdf.set_font('Arial', '', 14)
    pdf.cell(0, 20, 'Final Project Report with Kaggle Results', 0, 1, 'C')
    pdf.cell(0, 20, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1, 'C')
    
    
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Project Summary and Results', 0, 1)
    pdf.ln(10)
    
    summary = f"""
    PROJECT OVERVIEW:
    
    Machine Learning Competition: House Prices - Advanced Regression Techniques
    Objective: Predict sales prices for residential homes in Ames, Iowa
    
    KEY RESULTS:
    
    Model Performance:
    - Best Algorithm: {meta['best_model']}
    - Cross-Validation RMSE: {meta['cv_results'][meta['best_model']]['mean_rmse']:.4f}
    - Final Training RMSE: {meta['final_metrics']['RMSE']:.4f}
    
    Kaggle Competition:
    - Public Leaderboard Score: {kaggle_score}
    - Estimated Ranking: {ranking}
    - Total Competitors: {total_competitors}
    
    Technical Implementation:
    - Models Tested: {len(meta['cv_results'])}
    - Features Used: {len(meta['numeric_feats']) + len(meta['categorical_feats'])}
    - Validation Method: {meta.get('n_splits', 5)}-fold Cross-Validation
    - Hyperparameter Tuning: RandomizedSearchCV
    
    PREDICTION SUMMARY:
    - Houses Predicted: 1459
    - Price Range: $40,468 - $180,394
    - Average Price: $110,282
    
    """
    
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, summary)
    
    
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Model Performance Comparison', 0, 1)
    pdf.ln(10)
    
    
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(60, 8, 'Model', 1, 0, 'C')
    pdf.cell(40, 8, 'RMSE', 1, 0, 'C')
    pdf.cell(40, 8, 'Std Dev', 1, 1, 'C')
    
    pdf.set_font('Arial', '', 12)
    sorted_models = sorted(meta['cv_results'].items(), key=lambda x: x[1]['mean_rmse'])
    for model_name, metrics in sorted_models:
        pdf.cell(60, 8, model_name, 1, 0, 'C')
        pdf.cell(40, 8, f"{metrics['mean_rmse']:.4f}", 1, 0, 'C')
        pdf.cell(40, 8, f"{metrics['std_rmse']:.4f}", 1, 1, 'C')
    
    
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Methodology and Technical Approach', 0, 1)
    pdf.ln(10)
    
    methodology = """
    DATA PREPROCESSING:
    - Log transformation of SalePrice target variable
    - Median imputation for missing numeric values
    - Mode imputation for missing categorical values
    - Standard scaling of numeric features
    - One-hot encoding of categorical features
    
    FEATURE ENGINEERING:
    - TotalSF: Combined square footage (Basement + 1st + 2nd floor)
    - TotalBath: Total bathroom count
    - Age: Property age (Year Sold - Year Built)
    - IsRemodeled: Binary indicator for remodeling
    - OverallGrade: Combined quality and condition score
    
    MODEL SELECTION:
    - Tested 6 regression algorithms
    - RandomizedSearchCV for hyperparameter optimization
    - 5-fold cross-validation for robust evaluation
    - Root Mean Squared Error as primary metric
    
    ALGORITHMS IMPLEMENTED:
    - Ridge Regression (L2 regularization)
    - Lasso Regression (L1 regularization)
    - ElasticNet (Combined L1 + L2)
    - Random Forest (Ensemble method)
    - Gradient Boosting (Sequential ensemble)
    - XGBoost (Optimized gradient boosting)
    """
    
    pdf.multi_cell(0, 8, methodology)
    
    
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Conclusion and Future Work', 0, 1)
    pdf.ln(10)
    
    conclusion = f"""
    PROJECT SUCCESS:
    The project successfully implemented a comprehensive machine learning pipeline for house price prediction, achieving a competitive Kaggle score of {kaggle_score}. The systematic approach to model selection, hyperparameter tuning, and feature engineering demonstrated the effectiveness of methodical ML workflow design.
    
    KEY ACHIEVEMENTS:
    - Implemented production-ready ML pipeline with separate training and inference scripts
    - Compared multiple algorithms with systematic hyperparameter optimization
    - Achieved robust performance validation through cross-validation
    - Successfully participated in Kaggle competition with respectable results
    
    FUTURE IMPROVEMENTS:
    - Ensemble methods combining multiple models
    - Advanced feature engineering with domain expertise
    - Neural networks for complex pattern recognition
    - Integration of external data sources (schools, crime, amenities)
    - Web application for real-time price predictions
    """
    
    pdf.multi_cell(0, 8, conclusion)
    
    
    pdf_output = 'final_kaggle_report.pdf'
    pdf.output(pdf_output)
    
    print(f"Final report saved: {pdf_output}")
   

if __name__ == '__main__':
    update_report()