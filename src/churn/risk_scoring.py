import pandas as pd
import numpy as np
from typing import Dict, List


class RiskScorer:
    def __init__(self, config: Dict = None):
        self.config = config or {}

    def assign_risk_level(
        self, 
        days_since_last: int,
        churn_probability: float = None
    ) -> str:
        if churn_probability is not None and churn_probability >= 0.8:
            return 'Very High'
        elif days_since_last > 180:
            return 'Very High'
        elif days_since_last > 120:
            return 'High'
        elif days_since_last > 90:
            return 'Medium'
        elif days_since_last > 60:
            return 'Low'
        else:
            return 'Very Low'

    def calculate_churn_probability(
        self,
        model,
        X: np.ndarray
    ) -> np.ndarray:
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X)[:, 1]
        else:
            raise ValueError("Model does not have predict_proba method")

    def prioritize_customers(
        self,
        df: pd.DataFrame,
        value_col: str = 'total_spent',
        risk_col: str = 'churn_probability',
        value_threshold_percentile: float = 75,
        risk_threshold: float = 0.5
    ) -> pd.DataFrame:
        df = df.copy()
        
        high_value_threshold = df[value_col].quantile(value_threshold_percentile / 100)
        
        at_risk = df[
            (df[risk_col] >= risk_threshold) & 
            (df[value_col] >= high_value_threshold)
        ].copy()
        
        at_risk['priority_score'] = (
            (at_risk[risk_col] * 0.5) + 
            ((at_risk[value_col] - high_value_threshold) / (df[value_col].max() - high_value_threshold) * 0.5)
        )
        
        at_risk = at_risk.sort_values('priority_score', ascending=False)
        
        return at_risk

    def get_risk_distribution(self, df: pd.DataFrame, risk_col: str = 'risk_level') -> pd.DataFrame:
        distribution = df[risk_col].value_counts().reset_index()
        distribution.columns = ['risk_level', 'customer_count']
        
        risk_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        distribution['risk_level'] = pd.Categorical(
            distribution['risk_level'],
            categories=risk_order,
            ordered=True
        )
        
        distribution = distribution.sort_values('risk_level')
        distribution['pct_customers'] = (
            distribution['customer_count'] / distribution['customer_count'].sum() * 100
        ).round(2)
        
        return distribution

    def assign_risk_scores_to_dataframe(
        self,
        df: pd.DataFrame,
        days_col: str = 'days_since_last',
        probability_col: str = 'churn_probability'
    ) -> pd.DataFrame:
        df = df.copy()
        
        df['risk_level'] = df.apply(
            lambda row: self.assign_risk_level(
                row[days_col],
                row.get(probability_col)
            ),
            axis=1
        )
        
        return df

    def get_revenue_at_risk(
        self,
        df: pd.DataFrame,
        value_col: str = 'total_spent',
        risk_col: str = 'risk_level',
        high_risk_levels: List[str] = None
    ) -> Dict:
        if high_risk_levels is None:
            high_risk_levels = ['High', 'Very High']
        
        at_risk_df = df[df[risk_col].isin(high_risk_levels)]
        
        revenue_at_risk = at_risk_df[value_col].sum()
        total_revenue = df[value_col].sum()
        
        return {
            'revenue_at_risk': revenue_at_risk,
            'pct_revenue_at_risk': (revenue_at_risk / total_revenue * 100) if total_revenue > 0 else 0,
            'customers_at_risk': len(at_risk_df),
            'pct_customers_at_risk': (len(at_risk_df) / len(df) * 100) if len(df) > 0 else 0,
            'avg_customer_value_at_risk': at_risk_df[value_col].mean() if len(at_risk_df) > 0 else 0,
        }

    def get_risk_summary_by_segment(
        self,
        df: pd.DataFrame,
        segment_col: str = 'value_tier',
        risk_col: str = 'risk_level',
        value_col: str = 'total_spent'
    ) -> pd.DataFrame:
        summary = df.groupby([segment_col, risk_col], observed=True).agg({
            'customer_unique_id': 'count',
            value_col: 'sum'
        }).reset_index()
        
        summary.columns = [segment_col, risk_col, 'customer_count', 'total_value']
        
        return summary

    def recommend_interventions(self, risk_level: str) -> List[str]:
        interventions = {
            'Very High': [
                'Immediate personal outreach via phone call',
                'Exclusive win-back discount (30-40% off)',
                'Free shipping on next order',
                'Personalized product recommendations'
            ],
            'High': [
                'Targeted email campaign with special offer',
                'Loyalty points bonus',
                'Discount code (20-25% off)',
                'Customer satisfaction survey'
            ],
            'Medium': [
                'Re-engagement email series',
                'Early access to new products',
                'Bundle offers',
                'Product review request'
            ],
            'Low': [
                'Regular marketing communications',
                'Seasonal promotions',
                'Newsletter with value content'
            ],
            'Very Low': [
                'Standard communications',
                'Loyalty program updates',
                'Cross-sell recommendations'
            ]
        }
        
        return interventions.get(risk_level, [])

    def get_full_risk_assessment(
        self,
        df: pd.DataFrame,
        model=None,
        X: np.ndarray = None
    ) -> pd.DataFrame:
        df = df.copy()
        
        if model is not None and X is not None:
            df['churn_probability'] = self.calculate_churn_probability(model, X)
        
        if 'days_since_last' in df.columns:
            df = self.assign_risk_scores_to_dataframe(df)
        
        return df
