# house_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print('HOUSE PRICES DATA ANALYSIS')
    print('=============================')
    
    
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
    
    print(f'Train data: {train.shape}')
    print(f'Test data: {test.shape}')
    
   
    print(f'\n Price Statistics:')
    print(f'   - Min: ${train["SalePrice"].min():,.0f}')
    print(f'   - Max: ${train["SalePrice"].max():,.0f}')
    print(f'   - Mean: ${train["SalePrice"].mean():,.0f}')
    print(f'   - Median: ${train["SalePrice"].median():,.0f}')
    
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    sns.histplot(train['SalePrice'], kde=True)
    plt.title('Distribution of Sale Prices')
    plt.xlabel('Sale Price ($)')
    
    plt.subplot(2, 2, 2)
    sns.scatterplot(data=train, x='GrLivArea', y='SalePrice')
    plt.title('Price vs Living Area')
    plt.xlabel('Living Area (sq ft)')
    plt.ylabel('Sale Price ($)')
    
    plt.subplot(2, 2, 3)
    sns.boxplot(data=train, x='OverallQual', y='SalePrice')
    plt.title('Price by Overall Quality')
    plt.xlabel('Overall Quality')
    plt.ylabel('Sale Price ($)')
    
    plt.subplot(2, 2, 4)
    top_neighborhoods = train.groupby('Neighborhood')['SalePrice'].mean().nlargest(10)
    sns.barplot(x=top_neighborhoods.values, y=top_neighborhoods.index)
    plt.title('Top 10 Neighborhoods by Average Price')
    plt.xlabel('Average Price ($)')
    
    plt.tight_layout()
    plt.savefig('house_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print('Analysis saved to house_analysis.png')

if __name__ == '__main__':
    main()