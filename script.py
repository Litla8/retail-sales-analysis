import os, textwrap, nbformat as nbf
from nbconvert import HTMLExporter

os.makedirs('output', exist_ok=True)

py_code = r'''import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Project Title: Retail Sales Performance Analysis & Dashboard
# Tech Stack: Python, NumPy, Pandas, Matplotlib
# Dataset: Sample Superstore Sales Dataset
# ============================================================

# ------------------------------------------------------------
# 1. Data Loading & Cleaning
# ------------------------------------------------------------
print("STEP 1: Data Loading & Cleaning")

file_path = "Sample - Superstore.csv"  # Update this path if needed

df = pd.read_csv(file_path, encoding="windows-1252")

print("Original shape:", df.shape)

# Remove duplicates and missing values
missing_before = df.isna().sum().sum()
duplicates_before = df.duplicated().sum()

df = df.drop_duplicates().copy()
df = df.dropna().copy()

# Convert date columns
if 'Order Date' in df.columns:
    df['Order Date'] = pd.to_datetime(df['Order Date'])
if 'Ship Date' in df.columns:
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])

# Derived columns
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Month_Name'] = df['Order Date'].dt.strftime('%b')
df['Quarter'] = df['Order Date'].dt.quarter
df['Order_Month'] = df['Order Date'].dt.to_period('M').astype(str)
df['Profit Margin'] = np.where(df['Sales'] != 0, (df['Profit'] / df['Sales']) * 100, 0)
df['Sales Category'] = pd.qcut(df['Sales'], q=3, labels=['Low', 'Medium', 'High'])
df['Shipping Days'] = (df['Ship Date'] - df['Order Date']).dt.days

print("Missing values before cleaning:", missing_before)
print("Duplicate rows before cleaning:", duplicates_before)
print("Cleaned shape:", df.shape)

# ------------------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# ------------------------------------------------------------
print("\nSTEP 2: Exploratory Data Analysis")

total_sales = df['Sales'].sum()
total_profit = df['Profit'].sum()
total_quantity = df['Quantity'].sum()
avg_order_value = df['Sales'].mean()

print(f"Total Sales: {total_sales:,.2f}")
print(f"Total Profit: {total_profit:,.2f}")
print(f"Total Quantity: {total_quantity:,}")
print(f"Average Order Value: {avg_order_value:,.2f}")

# YoY growth
yearly_summary = df.groupby('Year')[['Sales', 'Profit']].sum().sort_index()
yearly_summary['YoY Sales Growth %'] = yearly_summary['Sales'].pct_change() * 100
yearly_summary['YoY Profit Growth %'] = yearly_summary['Profit'].pct_change() * 100

# MoM growth
monthly_summary = df.groupby('Order_Month')[['Sales', 'Profit']].sum().sort_index()
monthly_summary['MoM Sales Growth %'] = monthly_summary['Sales'].pct_change() * 100
monthly_summary['MoM Profit Growth %'] = monthly_summary['Profit'].pct_change() * 100

# Product performance
product_perf = df.groupby('Product Name')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
top10_products_sales = product_perf.head(10)
bottom10_products_sales = product_perf.tail(10).sort_values('Sales', ascending=True)
top10_products_profit = product_perf.sort_values('Profit', ascending=False).head(10)
bottom10_products_profit = product_perf.sort_values('Profit', ascending=True).head(10)

# Segment analysis
region_perf = df.groupby('Region')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
state_perf = df.groupby('State')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
category_perf = df.groupby('Category')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
subcat_perf = df.groupby('Sub-Category')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
segment_perf = df.groupby('Segment')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)
shipmode_perf = df.groupby('Ship Mode')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False)

# ------------------------------------------------------------
# 3. Advanced Analysis
# ------------------------------------------------------------
print("\nSTEP 3: Advanced Analysis")

# Seasonality
sales_seasonality = df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
peak_month = monthly_summary['Sales'].idxmax()

# Discount vs Profit
corr_discount_profit = df[['Discount', 'Profit']].corr().iloc[0, 1]

# Correlation matrix
numeric_cols = ['Sales', 'Quantity', 'Discount', 'Profit', 'Profit Margin', 'Shipping Days']
corr_matrix = df[numeric_cols].corr()

# Profitability by segment and category
segment_profitability = df.groupby('Segment')[['Sales', 'Profit']].sum()
category_profitability = df.groupby('Category')[['Sales', 'Profit']].sum()

# Loss-making products and regions
loss_products = df.groupby('Product Name')['Profit'].sum().sort_values().head(10)
loss_regions = df.groupby('Region')['Profit'].sum().sort_values()

# Outlier detection using IQR
Q1_sales = df['Sales'].quantile(0.25)
Q3_sales = df['Sales'].quantile(0.75)
IQR_sales = Q3_sales - Q1_sales
sales_outliers = df[(df['Sales'] < Q1_sales - 1.5 * IQR_sales) | (df['Sales'] > Q3_sales + 1.5 * IQR_sales)]

Q1_profit = df['Profit'].quantile(0.25)
Q3_profit = df['Profit'].quantile(0.75)
IQR_profit = Q3_profit - Q1_profit
profit_outliers = df[(df['Profit'] < Q1_profit - 1.5 * IQR_profit) | (df['Profit'] > Q3_profit + 1.5 * IQR_profit)]

print(f"Peak month by sales: {peak_month}")
print(f"Correlation between Discount and Profit: {corr_discount_profit:.2f}")
print(f"Sales outliers count: {len(sales_outliers)}")
print(f"Profit outliers count: {len(profit_outliers)}")

# ------------------------------------------------------------
# 4. Data Visualization (Matplotlib)
# ------------------------------------------------------------
print("\nSTEP 4: Data Visualization")

sns.set_theme(style='whitegrid')
fig, axes = plt.subplots(3, 3, figsize=(22, 16))
fig.suptitle('Retail Sales Performance Analysis Dashboard', fontsize=20, fontweight='bold')

# 1 Monthly sales trend
monthly_plot = monthly_summary.reset_index()
axes[0, 0].plot(monthly_plot.index, monthly_plot['Sales'], color='royalblue', marker='o', linewidth=2)
axes[0, 0].set_title('Monthly Sales Trend')
axes[0, 0].set_xlabel('Month Index')
axes[0, 0].set_ylabel('Sales')

# 2 Yearly sales and profit
yearly_plot = yearly_summary.reset_index()
axes[0, 1].plot(yearly_plot['Year'], yearly_plot['Sales'], marker='o', label='Sales')
axes[0, 1].plot(yearly_plot['Year'], yearly_plot['Profit'], marker='s', label='Profit')
axes[0, 1].set_title('Yearly Sales & Profit Trend')
axes[0, 1].legend()

# 3 Top regions by sales
region_perf['Sales'].plot(kind='bar', ax=axes[0, 2], color='teal')
axes[0, 2].set_title('Sales by Region')
axes[0, 2].tick_params(axis='x', rotation=20)

# 4 Top 10 products by sales
top10_products_sales['Sales'].sort_values().plot(kind='barh', ax=axes[1, 0], color='darkorange')
axes[1, 0].set_title('Top 10 Products by Sales')

# 5 Bottom performing products
bottom10_products_sales['Sales'].plot(kind='barh', ax=axes[1, 1], color='crimson')
axes[1, 1].set_title('Bottom 10 Products by Sales')

# 6 Sales contribution by segment
segment_perf['Sales'].plot(kind='pie', autopct='%1.1f%%', ax=axes[1, 2], startangle=90)
axes[1, 2].set_ylabel('')
axes[1, 2].set_title('Sales Contribution by Segment')

# 7 Correlation heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', ax=axes[2, 0])
axes[2, 0].set_title('Correlation Matrix')

# 8 Box plot sales by category
sns.boxplot(data=df, x='Category', y='Sales', ax=axes[2, 1])
axes[2, 1].set_title('Sales Distribution by Category')
axes[2, 1].tick_params(axis='x', rotation=15)

# 9 Discount distribution
axes[2, 2].hist(df['Discount'], bins=10, color='slateblue', edgecolor='black')
axes[2, 2].set_title('Discount Distribution')
axes[2, 2].set_xlabel('Discount')
axes[2, 2].set_ylabel('Frequency')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('retail_sales_dashboard.png', dpi=300, bbox_inches='tight')
# plt.show()

# Additional figure for category and state insights
fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
fig2.suptitle('Retail Sales Additional Insights', fontsize=18, fontweight='bold')

category_perf['Sales'].plot(kind='bar', ax=axes2[0, 0], color='seagreen')
axes2[0, 0].set_title('Category-wise Sales')
axes2[0, 0].tick_params(axis='x', rotation=15)

subcat_perf.head(10)['Sales'].sort_values().plot(kind='barh', ax=axes2[0, 1], color='mediumpurple')
axes2[0, 1].set_title('Top 10 Sub-Categories by Sales')

sns.boxplot(data=df, x='Category', y='Profit', ax=axes2[1, 0])
axes2[1, 0].set_title('Profit Distribution by Category')
axes2[1, 0].tick_params(axis='x', rotation=15)

state_perf.head(10)['Sales'].sort_values().plot(kind='barh', ax=axes2[1, 1], color='steelblue')
axes2[1, 1].set_title('Top 10 States by Sales')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('retail_sales_additional_insights.png', dpi=300, bbox_inches='tight')
# plt.show()

# ------------------------------------------------------------
# 5. Insights & Business Recommendations
# ------------------------------------------------------------
print("\nSTEP 5: Insights & Business Recommendations")

insights = [
    "1. Sales show clear monthly fluctuations, indicating seasonality and strong peak periods.",
    "2. Discount and profit have a negative relationship, which means aggressive discounting is reducing profitability.",
    "3. Some products and regions are consistently loss-making and need corrective action.",
    "4. Consumer segment contributes a major share of sales, making it a high-priority target for campaigns.",
    "5. Category and sub-category performance differ significantly, so inventory and marketing should be optimized separately."
]

recommendations = [
    "1. Focus promotions during historically strong months to maximize seasonal demand.",
    "2. Review discount policies for low-margin and loss-making products.",
    "3. Reduce inventory or renegotiate pricing for underperforming products.",
    "4. Strengthen marketing in top-performing segments and regions.",
    "5. Monitor outliers in sales and profit to detect unusual business events quickly."
]

for line in insights:
    print(line)

print("\nBusiness Recommendations:")
for line in recommendations:
    print(line)

# ------------------------------------------------------------
# 6. Export Deliverables
# ------------------------------------------------------------
processed_file = 'retail_sales_processed.csv'
yearly_file = 'retail_sales_yearly_summary.csv'
monthly_file = 'retail_sales_monthly_summary.csv'
product_file = 'retail_sales_product_performance.csv'
insights_file = 'retail_sales_insights.txt'

df.to_csv(processed_file, index=False)
yearly_summary.to_csv(yearly_file)
monthly_summary.to_csv(monthly_file)
product_perf.to_csv(product_file)

with open(insights_file, 'w', encoding='utf-8') as f:
    f.write('Retail Sales Performance Analysis - Insights & Recommendations\n')
    f.write('=' * 70 + '\n\n')
    f.write('Key Insights\n')
    f.write('-' * 20 + '\n')
    for line in insights:
        f.write(line + '\n')
    f.write('\nBusiness Recommendations\n')
    f.write('-' * 30 + '\n')
    for line in recommendations:
        f.write(line + '\n')

print("\nFiles exported successfully:")
print(processed_file)
print(yearly_file)
print(monthly_file)
print(product_file)
print(insights_file)
print("retail_sales_dashboard.png")
print("retail_sales_additional_insights.png")
'''

py_path = 'output/p2_retail_sales_analysis.py'
with open(py_path, 'w', encoding='utf-8') as f:
    f.write(py_code)

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell('# Retail Sales Performance Analysis & Dashboard\n\nUsing NumPy, Pandas, and Matplotlib'),
    nbf.v4.new_markdown_cell('## Objective\nAnalyze 4 years of retail sales data for a superstore to discover key business insights, trends, and patterns, and generate actionable business recommendations.'),
    nbf.v4.new_code_cell(py_code)
]

ipynb_path = 'output/p2_retail_sales_analysis.ipynb'
with open(ipynb_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

html_exporter = HTMLExporter()
html_data, _ = html_exporter.from_notebook_node(nb)
html_path = 'output/p2_retail_sales_analysis.html'
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_data)

readme = '''🚀 Retail Sales Analysis — Business Insights from Superstore Data

📌 Summary

End-to-end exploratory data analysis on 4 years of retail sales data to uncover seasonal trends, profitability, and customer segment behavior. Built in a reproducible notebook with clean structure and dependencies.

🎯 Objectives

- Identify peak sales periods and seasonality
- Analyze discount impacts on overall profitability
- Extract time-based features such as year, month, and quarter
- Visualize sales distributions across products, regions, and categories
- Generate actionable recommendations for business improvement

📊 Dataset

- **Dataset:** Sample Superstore Sales Dataset
- **Recommended Source:** https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
- **Alternative Sources:**
  - https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting
  - https://www.kaggle.com/datasets/laibaanwer/superstore-sales-dataset
- **Expected File Name:** `Sample - Superstore.csv`

🧠 Approach

- Data loading and cleaning
- Date conversion and feature engineering
- EDA and sales/profit trend analysis
- Advanced analysis including correlation, seasonality, and outlier detection
- Dashboard creation with multiple charts
- Insights and recommendations export

📈 Deliverables

- Jupyter Notebook (`.ipynb`) with clean, well-commented code
- Python script (`.py`) version
- HTML export (`.html`) for browser viewing
- High-quality PNG charts
- CSV outputs for processed data and summaries
- Final insights and recommendations text file

🗂️ Suggested Project Structure

```text
retail-sales-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── p2_retail_sales_analysis.ipynb
├── p2_retail_sales_analysis.py
├── p2_retail_sales_analysis.html
├── Sample - Superstore.csv
├── retail_sales_processed.csv
├── retail_sales_yearly_summary.csv
├── retail_sales_monthly_summary.csv
├── retail_sales_product_performance.csv
├── retail_sales_insights.txt
├── retail_sales_dashboard.png
└── retail_sales_additional_insights.png
```

▶️ Run Locally

```bash
pip install -r requirements.txt
jupyter notebook p2_retail_sales_analysis.ipynb
```

🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

👤 Author

Lalit Rao — https://github.com/Litla8
'''

with open('output/README_Retail_Sales_Project2.md', 'w', encoding='utf-8') as f:
    f.write(readme)

requirements = 'numpy>=1.23\npandas>=1.5\nmatplotlib>=3.6\nseaborn>=0.12\njupyter>=1.0\n'
with open('output/requirements_project2.txt', 'w', encoding='utf-8') as f:
    f.write(requirements)

license_text = '''MIT License

Copyright (c) 2026 Lalit Rao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''
with open('output/LICENSE_project2', 'w', encoding='utf-8') as f:
    f.write(license_text)

gitignore = '''.ipynb_checkpoints/
__pycache__/
*.py[cod]
venv/
.env/
.vscode/
.idea/
.DS_Store
Thumbs.db
desktop.ini
*.log
'''
with open('output/.gitignore_project2', 'w', encoding='utf-8') as f:
    f.write(gitignore)

print('Generated project 2 starter files.')