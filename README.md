# Customer Segmentation & Retention Analysis

A comprehensive Python pipeline for customer segmentation, churn prediction, and revenue optimization.

## Features

- **RFM Segmentation**: Recency, Frequency, Monetary analysis with business-logic scoring
- **Behavioral Segmentation**: Payment behavior, satisfaction levels, shipping preferences
- **Geographic Segmentation**: Location-based analysis with customer lifecycle stages
- **Persona Clustering**: K-Means clustering for 6 customer personas
- **Churn Prediction**: Gradient Boosting model with 82%+ accuracy
- **Survival Analysis**: Kaplan-Meier curves and Cox Proportional Hazard models
- **Product Recommendations**: Market basket analysis and cross-sell recommendations
- **Visualization**: 10 static (PNG) + 10 interactive (HTML) charts
- **Reporting**: Executive summary and recommendations playbook

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run complete analysis
python run_analysis.py

# Launch Streamlit dashboard
streamlit run dashboard.py
```

## Project Structure

```
customer_segmentation_and_retention_analysis/
├── src/
│   ├── config.py                    # Configuration
│   ├── data_processing/             # Data loading & anonymization
│   ├── segmentation/                # RFM, Behavioral, Geographic, Clustering
│   ├── churn/                       # Features, Model, Survival, Risk
│   ├── recommendations/             # Market Basket, Cross-Sell, NBA
│   ├── visualization/               # Static & Interactive plots
│   └── export/                      # CSV & Report generation
├── models/                          # Saved pickle models
├── exports/
│   ├── csv/                         # Customer segments, predictions, recommendations
│   ├── visualizations/
│   │   ├── static/                  # PNG charts
│   │   └── interactive/             # HTML dashboards
│   └── reports/                     # Executive summary, playbook
├── run_analysis.py                  # Main execution script
├── new.ipynb                        # Original analysis notebook
├── requirements.txt
└── README.md
```

## Key Outputs

### Streamlit Dashboard

Launch the interactive dashboard:
```bash
streamlit run dashboard.py
```

The dashboard includes:
- **Executive Summary**: KPIs, metrics, and model performance
- **Customer Segments**: RFM tiers and persona distribution
- **Churn Analysis**: Risk distribution and probability analysis
- **At-Risk Customers**: Priority intervention list
- **Visualizations**: Static (PNG) and interactive (HTML) charts
- **Reports**: Executive summary, recommendations playbook, technical docs

### CSV Exports
- `customer_segments_final.csv`: Complete segmentation for 93K+ customers
- `churn_predictions.csv`: Churn probability and risk levels
- `at_risk_customers_priority.csv`: High-value at-risk customers
- `product_recommendations.csv`: Personalized recommendations
- `executive_metrics.csv`: KPI summary

### Visualizations
- RFM distribution and 3D scatter
- Persona clusters (t-SNE)
- Churn risk distribution
- Feature importance
- Survival curves
- Cohort retention heatmaps
- CLV by segment
- Revenue Pareto analysis

### Reports
- `executive_summary.md`: Business-focused KPIs and insights
- `recommendations_playbook.md`: Segment-specific retention strategies
- `technical_documentation.md`: Implementation details

## Configuration

Edit `src/config.py` to adjust:
- Churn threshold (default: 90 days)
- Number of persona clusters (default: 6)
- Model hyperparameters
- Export paths

## Model Usage

```python
import pickle

# Load model
with open('models/churn_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']

# Predict churn probability
predictions = model.predict_proba(new_features)[:, 1]
```

## Anonymization

All customer IDs are anonymized using SHA-256 hashing before export. Original IDs are never exposed in output files.

## Requirements

- Python 3.9+
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- lifelines >= 0.30.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- plotly >= 5.15.0

## License

MIT License
