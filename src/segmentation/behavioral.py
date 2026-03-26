import pandas as pd
import numpy as np
from typing import Dict


class BehavioralSegmenter:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.behavior_df = None

    def calculate_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        behavior = df.groupby('customer_unique_id').agg({
            'payment_value': ['sum', 'mean', 'std'],
            'payment_installments': 'mean',
            'review_score': 'mean',
            'freight_value': 'mean',
            'product_category_name_english': 'nunique',
            'order_id': 'nunique',
        }).reset_index()
        
        behavior.columns = [
            'customer_unique_id',
            'total_spent',
            'avg_order_value',
            'order_value_std',
            'avg_installments',
            'avg_review_score',
            'avg_freight',
            'unique_categories',
            'order_count',
        ]
        
        behavior['order_value_std'] = behavior['order_value_std'].fillna(0)
        
        self.behavior_df = behavior
        return behavior

    def categorize_payment_behavior(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        behavior_df = behavior_df.copy()
        
        def payment_behavior(row):
            if row['avg_installments'] >= 6:
                return 'Installment_Lover'
            elif row['avg_installments'] >= 3:
                return 'Moderate_Installer'
            elif row['avg_installments'] > 1:
                return 'Light_Installer'
            else:
                return 'Full_Payer'
        
        behavior_df['payment_behavior'] = behavior_df.apply(payment_behavior, axis=1)
        return behavior_df

    def categorize_satisfaction(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        behavior_df = behavior_df.copy()
        
        def satisfaction_level(score):
            if score >= 4.5:
                return 'Highly_Satisfied'
            elif score >= 4.0:
                return 'Satisfied'
            elif score >= 3.0:
                return 'Neutral'
            elif score >= 2.0:
                return 'Dissatisfied'
            else:
                return 'Very_Dissatisfied'
        
        behavior_df['satisfaction_level'] = behavior_df['avg_review_score'].apply(satisfaction_level)
        return behavior_df

    def categorize_shipping_preference(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        behavior_df = behavior_df.copy()
        
        median_freight = behavior_df['avg_freight'].median()
        
        def shipping_pref(freight):
            if freight > median_freight * 2:
                return 'Premium_Shipping'
            elif freight > median_freight:
                return 'Standard_Plus'
            else:
                return 'Budget_Shipping'
        
        behavior_df['shipping_preference'] = behavior_df['avg_freight'].apply(shipping_pref)
        return behavior_df

    def categorize_diversity(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        behavior_df = behavior_df.copy()
        
        def diversity_level(categories):
            if categories >= 5:
                return 'Highly_Diverse'
            elif categories >= 3:
                return 'Moderately_Diverse'
            elif categories >= 2:
                return 'Low_Diversity'
            else:
                return 'Single_Category'
        
        behavior_df['category_diversity'] = behavior_df['unique_categories'].apply(diversity_level)
        return behavior_df

    def get_behavioral_profiles(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        behavior_df['behavioral_profile'] = (
            behavior_df['payment_behavior'] + '_' + 
            behavior_df['satisfaction_level']
        )
        return behavior_df

    def get_behavior_summary(self, behavior_df: pd.DataFrame) -> pd.DataFrame:
        summary = behavior_df.groupby('behavioral_profile', observed=True).agg({
            'customer_unique_id': 'count',
            'total_spent': 'mean',
            'avg_review_score': 'mean',
            'order_count': 'mean',
            'unique_categories': 'mean'
        }).round(2)
        
        summary.columns = [
            'customer_count',
            'avg_total_spent',
            'avg_review',
            'avg_orders',
            'avg_unique_categories'
        ]
        
        summary['pct_customers'] = (
            summary['customer_count'] / summary['customer_count'].sum() * 100
        ).round(2)
        
        return summary.sort_values('customer_count', ascending=False)

    def run_full_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        behavior_df = self.calculate_behavioral_features(df)
        behavior_df = self.categorize_payment_behavior(behavior_df)
        behavior_df = self.categorize_satisfaction(behavior_df)
        behavior_df = self.categorize_shipping_preference(behavior_df)
        behavior_df = self.categorize_diversity(behavior_df)
        behavior_df = self.get_behavioral_profiles(behavior_df)
        return behavior_df
