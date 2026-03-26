import pandas as pd
import numpy as np
from typing import Dict


class GeographicSegmenter:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.geo_df = None

    def calculate_geographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        geo = df.groupby('customer_unique_id').agg({
            'customer_state': 'first',
            'customer_city': 'first',
            'order_purchase_timestamp': ['min', 'max', 'count'],
            'payment_value': 'sum',
        }).reset_index()
        
        geo.columns = [
            'customer_unique_id',
            'customer_state',
            'customer_city',
            'first_purchase',
            'last_purchase',
            'order_count',
            'total_spent',
        ]
        
        geo['first_purchase'] = pd.to_datetime(geo['first_purchase'])
        geo['last_purchase'] = pd.to_datetime(geo['last_purchase'])
        
        self.geo_df = geo
        return geo

    def assign_journey_stage(self, geo_df: pd.DataFrame) -> pd.DataFrame:
        geo_df = geo_df.copy()
        
        reference_date = geo_df['last_purchase'].max()
        geo_df['days_since_last'] = (reference_date - geo_df['last_purchase']).dt.days
        geo_df['customer_tenure'] = (
            geo_df['last_purchase'] - geo_df['first_purchase']
        ).dt.days
        
        def journey_stage(row):
            if row['order_count'] == 1 and row['days_since_last'] <= 30:
                return 'New_Customer'
            elif row['order_count'] == 1 and row['days_since_last'] > 30:
                return 'One_Time_Buyer'
            elif row['order_count'] >= 2 and row['days_since_last'] <= 30:
                return 'Active_Loyal'
            elif row['order_count'] >= 2 and row['days_since_last'] <= 90:
                return 'Regular'
            elif row['order_count'] >= 2 and row['days_since_last'] <= 180:
                return 'At_Risk'
            else:
                return 'Churned'
        
        geo_df['journey_stage'] = geo_df.apply(journey_stage, axis=1)
        
        stage_order = [
            'New_Customer',
            'One_Time_Buyer',
            'Active_Loyal',
            'Regular',
            'At_Risk',
            'Churned'
        ]
        
        geo_df['journey_stage'] = pd.Categorical(
            geo_df['journey_stage'],
            categories=stage_order,
            ordered=True
        )
        
        return geo_df

    def get_regional_summary(self, geo_df: pd.DataFrame) -> pd.DataFrame:
        summary = geo_df.groupby('customer_state').agg({
            'customer_unique_id': 'count',
            'total_spent': ['sum', 'mean'],
            'order_count': 'mean',
            'days_since_last': 'mean'
        }).round(2)
        
        summary.columns = [
            'customer_count',
            'total_revenue',
            'avg_customer_value',
            'avg_orders_per_customer',
            'avg_days_since_purchase'
        ]
        
        summary['pct_customers'] = (
            summary['customer_count'] / summary['customer_count'].sum() * 100
        ).round(2)
        
        return summary.sort_values('total_revenue', ascending=False)

    def get_top_cities_by_value(
        self, 
        geo_df: pd.DataFrame, 
        n: int = 20
    ) -> pd.DataFrame:
        city_summary = geo_df.groupby(['customer_state', 'customer_city']).agg({
            'customer_unique_id': 'count',
            'total_spent': 'sum'
        }).reset_index()
        
        city_summary.columns = ['state', 'city', 'customer_count', 'total_revenue']
        city_summary['avg_customer_value'] = (
            city_summary['total_revenue'] / city_summary['customer_count']
        ).round(2)
        
        return city_summary.nlargest(n, 'total_revenue')

    def get_journey_stage_summary(self, geo_df: pd.DataFrame) -> pd.DataFrame:
        summary = geo_df.groupby('journey_stage', observed=True).agg({
            'customer_unique_id': 'count',
            'total_spent': 'mean',
            'order_count': 'mean',
            'days_since_last': 'mean'
        }).round(2)
        
        summary.columns = [
            'customer_count',
            'avg_spent',
            'avg_orders',
            'avg_days_inactive'
        ]
        
        summary['pct_customers'] = (
            summary['customer_count'] / summary['customer_count'].sum() * 100
        ).round(2)
        
        return summary

    def run_full_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        geo_df = self.calculate_geographic_features(df)
        geo_df = self.assign_journey_stage(geo_df)
        return geo_df
