# report_generator.py
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
import os
from datetime import datetime

class HousePriceReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, 'House Price Prediction - Final Report', 0, 1, 'C')
        self.ln(5)
    
    def chapter_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(2)
    
    def chapter_body(self, body):
        self.set_font('Arial', '', 12)
        self.multi_cell(0, 8, body)
        self.ln()
    
    def add_model_comparison_table(self, results):
        self.chapter_title('Model Comparison Results')
        
        table_data = [['Model', 'RMSE', 'Std Dev', 'Rank']]
        sorted_models = sorted(results.items(), key=lambda x: x[1]['mean_rmse'])
        
        for i, (model_name, metrics) in enumerate(sorted_models, 1):
            table_data.append([
                model_name,
                f"{metrics['mean_rmse']:.4f}",
                f"{metrics['std_rmse']:.4f}",
                f"{i}"
            ])
        
        col_widths = [50, 30, 30, 20]
        self.set_font('Arial', 'B', 10)
        
        for i, row in enumerate(table_data):
            for j, item in enumerate(row):
                if i == 0:
                    self.set_fill_color(200, 200, 200)
                    self.cell(col_widths[j], 8, item, 1, 0, 'C', True)
                else:
                    self.set_fill_color(255, 255, 255)
                    self.cell(col_widths[j], 8, item, 1, 0, 'C')
            self.ln()
        
        self.ln(10)

def create_performance_charts(meta, output_dir='report_charts'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    plt.figure(figsize=(10, 6))
    models = list(meta['cv_results'].keys())
    rmses = [meta['cv_results'][m]['mean_rmse'] for m in models]
    
    bars = plt.bar(models, rmses, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc', '#c2c2f0'])
    plt.title('Model Performance Comparison')
    plt.ylabel('RMSE')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, rmses):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    if meta.get('feature_importances'):
        best_model = meta['best_model']
        importances = meta['feature_importances']
        
        top_features = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15])
        
        plt.figure(figsize=(12, 8))
        plt.barh(list(top_features.keys()), list(top_features.values()))
        plt.title(f'Feature Importances - {best_model}')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    return output_dir

def generate_report():
    print('Generating comprehensive report...')
    
    with open('house_meta.json', 'r') as f:
        meta = json.load(f)
    
    model_data = joblib.load('house_best_model.joblib')
    best_pipe, numeric_feats, categorical_feats, meta_loaded = model_data
    
    charts_dir = create_performance_charts(meta)
    
    pdf = HousePriceReport()
    pdf.add_page()
    
    pdf.set_font('Arial', 'B', 20)
    pdf.cell(0, 40, 'HOUSE PRICE PREDICTION', 0, 1, 'C')
    pdf.set_font('Arial', '', 14)
    pdf.cell(0, 20, 'Final Project Report', 0, 1, 'C')
    pdf.cell(0, 20, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1, 'C')
    
    pdf.add_page()
    pdf.chapter_title('Executive Summary')
    summary = f"""
    Best Model: {meta['best_model']}
    Cross-Validation RMSE: {meta['cv_results'][meta['best_model']]['mean_rmse']:.4f}
    Number of Models Tested: {len(meta['cv_results'])}
    Training Features: {len(numeric_feats) + len(categorical_feats)}
    Validation Strategy: {meta.get('n_splits', 5)}-fold cross validation
    """
    pdf.chapter_body(summary)
    
    pdf.add_page()
    pdf.add_model_comparison_table(meta['cv_results'])
    
    pdf.chapter_title('Best Model Configuration')
    best_model_info = f"""
    Best Performing Model: {meta['best_model']}
    
    Optimal Hyperparameters:
    {json.dumps(meta['best_params'][meta['best_model']], indent=2)}
    
    Final Training Metrics:
    RMSE: {meta['final_metrics']['RMSE']:.4f}
    MAE: {meta['final_metrics']['MAE']:.4f}
    R2 Score: {meta['final_metrics']['R2']:.4f}
    Correlation: {meta['final_metrics']['Correlation']:.4f}
    """
    pdf.chapter_body(best_model_info)
    
    pdf.add_page()
    pdf.chapter_title('Feature Engineering')
    feature_info = f"""
    Numeric Features ({len(numeric_feats)}):
    {', '.join(numeric_feats[:10])}{'...' if len(numeric_feats) > 10 else ''}
    
    Categorical Features ({len(categorical_feats)}):
    {', '.join(categorical_feats)}
    
    Engineered Features:
    TotalSF: Combined square footage
    TotalBath: Total bathroom count
    Age: Property age
    IsRemodeled: Remodeling indicator
    OverallGrade: Quality x Condition score
    """
    pdf.chapter_body(feature_info)
    
    pdf.add_page()
    pdf.chapter_title('Methodology')
    methodology = """
    Data Preprocessing:
    - Log transformation of target variable
    - Median imputation for numeric features
    - Mode imputation for categorical features
    - Standard scaling of numeric features
    - One-hot encoding of categorical features
    
    Model Selection:
    - Tested 6 regression algorithms
    - RandomizedSearchCV for hyperparameter optimization
    - 5-fold cross-validation
    
    Feature Engineering:
    - Created domain-specific features
    - Combined related measurements
    - Added interaction terms
    
    Evaluation:
    - Root Mean Squared Error primary metric
    - Multiple secondary metrics
    - Cross-validation for generalization
    """
    pdf.chapter_body(methodology)
    
    pdf_output = 'house_price_prediction_report.pdf'
    pdf.output(pdf_output)
    
    print(f'PDF report generated: {pdf_output}')
    print(f'Charts saved in: {charts_dir}/')
    
    return pdf_output

if __name__ == '__main__':
    generate_report()