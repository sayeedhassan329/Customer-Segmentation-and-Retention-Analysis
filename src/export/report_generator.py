import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional


class ReportGenerator:
    def __init__(self):
        self.report_date = datetime.now().strftime('%Y-%m-%d')

    def _ensure_dir(self, filepath: str) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    def calculate_key_metrics(self, all_data: dict) -> dict:
        metrics = {}
        
        if 'comprehensive' in all_data:
            df = all_data['comprehensive']
            metrics['total_customers'] = len(df)
            metrics['avg_total_spent'] = df.get('monetary', df.get('total_spent', pd.Series([0]))).mean()
            metrics['median_total_spent'] = df.get('monetary', df.get('total_spent', pd.Series([0]))).median()
            metrics['total_revenue'] = df.get('monetary', df.get('total_spent', pd.Series([0]))).sum()
        
        if 'churn' in all_data:
            churn_df = all_data['churn']
            
            if 'will_churn' in churn_df.columns:
                metrics['churn_rate'] = churn_df['will_churn'].mean()
            elif 'risk_level' in churn_df.columns:
                high_risk = churn_df['risk_level'].isin(['High', 'Very High']).sum()
                metrics['churn_rate'] = high_risk / len(churn_df)
            else:
                metrics['churn_rate'] = 0
            
            metrics['retention_rate'] = 1 - metrics.get('churn_rate', 0)
            
            if 'risk_level' in churn_df.columns:
                high_value_tiers = ['Gold', 'Platinum']
                if 'value_tier' in churn_df.columns:
                    at_risk = churn_df[
                        (churn_df['risk_level'].isin(['High', 'Very High'])) &
                        (churn_df['value_tier'].isin(high_value_tiers))
                    ]
                else:
                    at_risk = churn_df[churn_df['risk_level'].isin(['High', 'Very High'])]
                
                metrics['high_value_at_risk'] = len(at_risk)
                
                if 'monetary' in churn_df.columns or 'total_spent' in churn_df.columns:
                    value_col = 'monetary' if 'monetary' in churn_df.columns else 'total_spent'
                    metrics['revenue_at_risk'] = at_risk[value_col].sum()
                else:
                    metrics['revenue_at_risk'] = 0
            else:
                metrics['high_value_at_risk'] = 0
                metrics['revenue_at_risk'] = 0
            
            if 'churn_probability' in churn_df.columns:
                metrics['avg_churn_probability'] = churn_df['churn_probability'].mean()
            else:
                metrics['avg_churn_probability'] = 0
        
        if 'rfm' in all_data:
            rfm = all_data['rfm']
            if 'value_tier' in rfm.columns:
                tier_counts = rfm['value_tier'].value_counts()
                metrics['platinum_customers'] = tier_counts.get('Platinum', 0)
                metrics['gold_customers'] = tier_counts.get('Gold', 0)
                metrics['silver_customers'] = tier_counts.get('Silver', 0)
                metrics['bronze_customers'] = tier_counts.get('Bronze', 0)
        
        if 'model_metrics' in all_data:
            metrics.update(all_data['model_metrics'])
        
        metrics['report_date'] = self.report_date
        
        return metrics

    def generate_executive_summary(
        self, 
        metrics: dict, 
        save_path: str
    ) -> str:
        self._ensure_dir(save_path)
        
        report = f"""# Customer Segmentation & Retention Analysis
## Executive Summary

**Report Date:** {metrics.get('report_date', self.report_date)}

---

## Key Performance Indicators

| Metric | Value |
|--------|-------|
| Total Customers | {metrics.get('total_customers', 0):,} |
| Average Customer Value | ${metrics.get('avg_total_spent', 0):,.2f} |
| Median Customer Value | ${metrics.get('median_total_spent', 0):,.2f} |
| Total Revenue | ${metrics.get('total_revenue', 0):,.2f} |
| Churn Rate | {metrics.get('churn_rate', 0):.1%} |
| Retention Rate | {metrics.get('retention_rate', 0):.1%} |
| Revenue at Risk | ${metrics.get('revenue_at_risk', 0):,.2f} |
| High-Value At-Risk Customers | {metrics.get('high_value_at_risk', 0):,} |

---

## Customer Segments Overview

| Segment | Customer Count |
|---------|----------------|
| Platinum | {metrics.get('platinum_customers', 0):,} |
| Gold | {metrics.get('gold_customers', 0):,} |
| Silver | {metrics.get('silver_customers', 0):,} |
| Bronze | {metrics.get('bronze_customers', 0):,} |

---

## Critical Insights

### 1. Revenue Concentration
The customer base shows a typical Pareto distribution where a small percentage of customers generate a significant portion of revenue.

### 2. Churn Risk
**{metrics.get('high_value_at_risk', 0):,}** high-value customers are at risk of churning, representing **${metrics.get('revenue_at_risk', 0):,.2f}** in potential lost revenue.

### 3. Retention Opportunity
With a current retention rate of **{metrics.get('retention_rate', 0):.1%}**, there is significant opportunity to improve customer lifetime value through targeted retention strategies.

### 4. Segment Performance
- **Platinum customers** represent the highest value tier with premium engagement
- **Gold customers** show strong purchasing behavior with growth potential
- **Silver customers** form the core customer base with moderate value
- **Bronze customers** represent entry-level engagement with conversion opportunities

### 5. Predictive Model Performance
The churn prediction model achieves an accuracy of **{metrics.get('accuracy', 0):.1%}** with a ROC-AUC score of **{metrics.get('roc_auc', 0):.3f}**, providing reliable risk identification.

---

## Immediate Actions Required

### 1. Win-Back Campaign (High Priority)
- **Target:** High-value at-risk customers ({metrics.get('high_value_at_risk', 0):,} customers)
- **Action:** Immediate personalized outreach with exclusive offers
- **Expected Impact:** 15-25% recovery rate, potential ${metrics.get('revenue_at_risk', 0) * 0.2:,.2f} saved

### 2. Loyalty Program Enhancement
- **Target:** Gold and Silver tier customers
- **Action:** Tier upgrade incentives and exclusive benefits
- **Expected Impact:** Increase retention by 10-15%

### 3. New Customer Onboarding
- **Target:** Bronze tier and new customers
- **Action:** Enhanced first-purchase experience and follow-up sequence
- **Expected Impact:** Improve conversion to repeat buyers by 20%

---

## Revenue Opportunities

### Short-Term (0-30 days)
1. **At-Risk Recovery:** Targeted win-back campaigns for high-value churned customers
2. **Cross-Sell Campaigns:** Product recommendations based on purchase history
3. **Seasonal Promotions:** Time-limited offers for inactive customers

### Medium-Term (30-90 days)
1. **Loyalty Program Launch:** Tiered rewards for repeat purchases
2. **Personalization Engine:** Dynamic product recommendations
3. **Referral Program:** Customer acquisition through existing customers

### Long-Term (90+ days)
1. **Customer Journey Optimization:** End-to-end experience improvements
2. **Predictive Analytics Expansion:** Advanced churn and CLV modeling
3. **Market Expansion:** Geographic and demographic growth strategies

---

## Next Steps

1. **Review at-risk customer list** and prioritize outreach based on value and churn probability
2. **Implement retention campaigns** for each segment with tailored messaging
3. **Monitor churn signals** weekly using the prediction model
4. **Track KPIs** monthly to measure campaign effectiveness
5. **Update model quarterly** with new data for improved accuracy

---

*Report generated by Customer Segmentation & Retention Analysis Pipeline*
"""
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        print(f"Generated executive summary: {save_path}")
        return save_path

    def generate_recommendations_playbook(
        self, 
        comprehensive_df: pd.DataFrame,
        save_path: str
    ) -> str:
        self._ensure_dir(save_path)
        
        report = f"""# Customer Retention & Growth Playbook

**Generated:** {self.report_date}

---

## Segment-Specific Strategies

### Platinum Customers
**Characteristics:**
- Highest value tier with premium engagement
- Frequent purchasers with high monetary value
- Strong brand loyalty

**Retention Strategies:**
1. **VIP Experience:** Exclusive access to new products and events
2. **Personal Shopper:** Dedicated support for purchase decisions
3. **Premium Rewards:** Enhanced loyalty points and benefits
4. **Priority Service:** Fast shipping and priority customer support

**Cross-Sell Opportunities:**
- Premium product bundles
- Complementary high-value items
- Exclusive limited editions

---

### Gold Customers
**Characteristics:**
- Strong purchasing behavior with growth potential
- Moderate to high frequency
- Above-average monetary value

**Retention Strategies:**
1. **Tier Upgrade Incentives:** Clear path to Platinum status
2. **Bundle Offers:** Value-packed product combinations
3. **Early Access:** Preview of sales and new products
4. **Loyalty Bonuses:** Extra points for repeat purchases

**Cross-Sell Opportunities:**
- Related product categories
- Subscription services
- Premium variants of purchased items

---

### Silver Customers
**Characteristics:**
- Core customer base with moderate value
- Occasional purchasers
- Growth potential through engagement

**Retention Strategies:**
1. **Engagement Campaigns:** Regular communication with value content
2. **Category Expansion:** Introduce new product categories
3. **Seasonal Promotions:** Time-limited offers to drive purchases
4. **Review Requests:** Encourage feedback and engagement

**Cross-Sell Opportunities:**
- Popular products in adjacent categories
- Bundle deals with high margin items
- Replenishment reminders

---

### Bronze Customers
**Characteristics:**
- Entry-level engagement
- One-time or infrequent purchasers
- Conversion opportunity to higher tiers

**Retention Strategies:**
1. **Welcome Series:** Educational content about products and benefits
2. **Second Purchase Discount:** Incentive for return purchase
3. **Category Education:** Showcase product variety and value
4. **Social Proof:** Reviews and testimonials in communications

**Cross-Sell Opportunities:**
- Best-sellers and popular items
- Starter bundles
- Low-risk entry products

---

## Churn Prevention Framework

### Early Warning Signals

| Signal | Threshold | Action |
|--------|-----------|--------|
| Days Since Last Purchase | > 60 days | Re-engagement email |
| Days Since Last Purchase | > 90 days | Personalized offer |
| Days Since Last Purchase | > 120 days | Win-back campaign |
| Days Since Last Purchase | > 180 days | Phone outreach |
| Review Score Drop | < 3.0 | Satisfaction survey |
| Order Frequency Drop | -50% | Retention offer |

### Intervention Playbook by Risk Level

#### Very High Risk (>180 days inactive)
**Action:** Immediate personal outreach
**Channel:** Phone call + Email
**Offer:** 30-40% discount + Free shipping
**Expected Recovery Rate:** 10-15%

#### High Risk (90-180 days)
**Action:** Targeted email campaign
**Channel:** Email + SMS
**Offer:** 20-25% discount
**Expected Recovery Rate:** 15-20%

#### Medium Risk (60-90 days)
**Action:** Re-engagement series
**Channel:** Email
**Offer:** 10-15% discount
**Expected Recovery Rate:** 20-30%

#### Low Risk (30-60 days)
**Action:** Regular communication
**Channel:** Email
**Offer:** Standard promotions
**Expected Recovery Rate:** 30-40%

---

## Revenue Optimization Strategies

### Upsell Opportunities
1. **Premium Versions:** Higher-value variants of purchased products
2. **Bulk Discounts:** Volume incentives for larger orders
3. **Subscription Upgrades:** Premium tier subscription offerings
4. **Add-On Services:** Extended warranties, gift wrapping, etc.

### Cross-Sell Framework
1. **Complementary Products:** Items that enhance purchased products
2. **Category Expansion:** Related product categories
3. **Seasonal Items:** Time-relevant product suggestions
4. **Bundle Creation:** Pre-packaged product combinations

### Pricing Strategy
- **Installment Users:** Higher CLV potential - offer financing options
- **Full Payment Users:** Premium positioning with exclusive offers
- **Price Sensitive:** Value bundles and promotional pricing

---

## Implementation Timeline

### Week 1-2: Quick Wins
- [ ] Launch at-risk customer outreach campaign
- [ ] Implement second-purchase discount for Bronze tier
- [ ] Send personalized offers to high-value at-risk customers

### Month 1: Foundation
- [ ] Establish weekly churn monitoring dashboard
- [ ] Create segment-specific email templates
- [ ] Launch loyalty program tier benefits

### Quarter 1: Scale
- [ ] Implement automated recommendation engine
- [ ] Deploy predictive churn alerts
- [ ] Expand cross-sell campaigns across segments

---

*Playbook generated by Customer Segmentation & Retention Analysis Pipeline*
"""
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        print(f"Generated recommendations playbook: {save_path}")
        return save_path

    def generate_technical_documentation(self, save_path: str) -> str:
        self._ensure_dir(save_path)
        
        report = """# Technical Documentation

## Customer Segmentation & Retention Analysis Pipeline

### Overview
This documentation describes the technical implementation of the customer segmentation and retention analysis pipeline.

---

## Architecture

### Module Structure
```
src/
├── config.py                    # Configuration management
├── data_processing/
│   ├── loader.py               # Data loading and validation
│   └── anonymizer.py           # Customer ID anonymization
├── segmentation/
│   ├── rfm.py                  # RFM analysis
│   ├── behavioral.py           # Behavioral segmentation
│   ├── geographic.py           # Geographic segmentation
│   └── clustering.py           # K-Means persona clustering
├── churn/
│   ├── features.py             # Feature engineering
│   ├── model.py                # Churn prediction model
│   ├── survival_analysis.py    # Survival analysis
│   └── risk_scoring.py         # Risk level assignment
├── recommendations/
│   ├── market_basket.py        # Association rules
│   ├── cross_sell.py           # Cross-sell recommendations
│   └── next_best_action.py     # NBA recommendations
├── visualization/
│   ├── static_plots.py         # Matplotlib visualizations
│   └── interactive_plots.py    # Plotly visualizations
└── export/
    ├── csv_exporter.py         # CSV export utilities
    └── report_generator.py     # Report generation
```

---

## Algorithms

### RFM Scoring
- Recency: Days since last purchase
- Frequency: Number of orders (business logic: 1=1, 2=2, 3-4=3, 5-9=4, 10+=5)
- Monetary: Total spending amount

### Churn Prediction
- Algorithm: Gradient Boosting Classifier
- Features: 11 behavioral and temporal features
- Target: Churn if days since last purchase > 90

### Clustering
- Algorithm: K-Means
- Features: RFM + behavioral + geographic features
- Clusters: 6 persona segments

---

## Model Artifacts

### Saved Models
- `models/churn_model.pkl`: Trained GradientBoostingClassifier
- Includes feature names and configuration

### Loading Models
```python
import pickle

with open('models/churn_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
predictions = model.predict_proba(new_features)[:, 1]
```

---

## Data Exports

### CSV Files
1. `customer_segments_final.csv`: Complete segmentation data
2. `churn_predictions.csv`: Churn probability and risk levels
3. `at_risk_customers_priority.csv`: High-value at-risk customers
4. `product_recommendations.csv`: Personalized recommendations
5. `executive_metrics.csv`: KPI summary

### Anonymization
All customer IDs are anonymized using SHA-256 hashing before export.

---

*Documentation generated by Customer Segmentation & Retention Analysis Pipeline*
"""
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        print(f"Generated technical documentation: {save_path}")
        return save_path
