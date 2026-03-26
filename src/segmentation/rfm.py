import pandas as pd
import numpy as np
from typing import Dict


class RFMAnalyzer:
    def __init__(self, config: Dict = None):
        self.config = config or {
            'recency_bins': 5,
            'frequency_bins': 5,
            'monetary_bins': 5,
            'value_tiers': ['Bronze', 'Silver', 'Gold', 'Platinum'],
        }
        self.rfm_df = None

    def calculate_rfm(self, df: pd.DataFrame) -> pd.DataFrame:
        reference_date = df['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
        
        rfm = df.groupby('customer_unique_id').agg({
            'order_purchase_timestamp': lambda x: (reference_date - x.max()).days,
            'order_id': 'nunique',
            'payment_value': 'sum'
        }).reset_index()
        
        rfm.columns = ['customer_unique_id', 'recency', 'frequency', 'monetary']
        
        self.rfm_df = rfm
        return rfm

    def score_recency(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        rfm_df = rfm_df.copy()
        rfm_df['r_score'] = pd.qcut(
            rfm_df['recency'], 
            q=self.config['recency_bins'], 
            labels=range(5, 0, -1),
            duplicates='drop'
        ).astype(int)
        return rfm_df

    def score_frequency(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        rfm_df = rfm_df.copy()
        
        def freq_label(x):
            if x >= 10:
                return 5
            elif x >= 5:
                return 4
            elif x >= 3:
                return 3
            elif x >= 2:
                return 2
            else:
                return 1
        
        rfm_df['f_score'] = rfm_df['frequency'].apply(freq_label)
        return rfm_df

    def score_monetary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        rfm_df = rfm_df.copy()
        rfm_df['m_score'] = pd.qcut(
            rfm_df['monetary'], 
            q=self.config['monetary_bins'], 
            labels=range(1, 6),
            duplicates='drop'
        ).astype(int)
        return rfm_df

    def assign_value_tier(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        rfm_df = rfm_df.copy()
        rfm_df['rfm_score'] = (
            rfm_df['r_score'].astype(str) + 
            rfm_df['f_score'].astype(str) + 
            rfm_df['m_score'].astype(str)
        )
        
        rfm_df['rfm_total'] = rfm_df['r_score'] + rfm_df['f_score'] + rfm_df['m_score']
        
        def assign_tier(score):
            if score >= 13:
                return 'Platinum'
            elif score >= 10:
                return 'Gold'
            elif score >= 6:
                return 'Silver'
            else:
                return 'Bronze'
        
        rfm_df['value_tier'] = rfm_df['rfm_total'].apply(assign_tier)
        
        tier_order = ['Bronze', 'Silver', 'Gold', 'Platinum']
        rfm_df['value_tier'] = pd.Categorical(
            rfm_df['value_tier'], 
            categories=tier_order, 
            ordered=True
        )
        
        return rfm_df

    def get_segment_summary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        summary = rfm_df.groupby('value_tier', observed=True).agg({
            'customer_unique_id': 'count',
            'recency': 'mean',
            'frequency': 'mean',
            'monetary': ['mean', 'sum'],
            'rfm_total': 'mean'
        }).round(2)
        
        summary.columns = [
            'customer_count', 
            'avg_recency_days', 
            'avg_frequency', 
            'avg_monetary',
            'total_monetary',
            'avg_rfm_score'
        ]
        
        summary['pct_customers'] = (
            summary['customer_count'] / summary['customer_count'].sum() * 100
        ).round(2)
        
        return summary

    def run_full_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        rfm_df = self.calculate_rfm(df)
        rfm_df = self.score_recency(rfm_df)
        rfm_df = self.score_frequency(rfm_df)
        rfm_df = self.score_monetary(rfm_df)
        rfm_df = self.assign_value_tier(rfm_df)
        return rfm_df
