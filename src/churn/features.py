import pandas as pd
import numpy as np
from typing import Tuple, Dict


class ChurnFeatureEngineer:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.feature_columns = None

    def create_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = df.groupby('customer_unique_id').agg({
            'order_purchase_timestamp': ['min', 'max', 'count'],
            'payment_value': ['sum', 'mean', 'std'],
            'review_score': ['mean', 'count'],
            'freight_value': 'mean',
            'payment_installments': 'mean',
            'product_category_name_english': 'nunique',
        }).reset_index()
        
        features.columns = [
            'customer_unique_id',
            'first_purchase',
            'last_purchase',
            'order_count',
            'total_spent',
            'avg_spent',
            'spent_std',
            'avg_review',
            'review_count',
            'avg_freight',
            'avg_installments',
            'unique_categories',
        ]
        
        features['first_purchase'] = pd.to_datetime(features['first_purchase'])
        features['last_purchase'] = pd.to_datetime(features['last_purchase'])
        
        features['spent_std'] = features['spent_std'].fillna(0)
        
        return features

    def create_temporal_features(
        self, 
        features_df: pd.DataFrame,
        reference_date: pd.Timestamp = None
    ) -> pd.DataFrame:
        features_df = features_df.copy()
        
        if reference_date is None:
            reference_date = features_df['last_purchase'].max()
        
        features_df['days_since_last'] = (
            reference_date - features_df['last_purchase']
        ).dt.days
        
        features_df['customer_tenure'] = (
            features_df['last_purchase'] - features_df['first_purchase']
        ).dt.days
        
        features_df['customer_tenure'] = features_df['customer_tenure'].replace(0, 1)
        
        features_df['purchase_frequency'] = (
            features_df['order_count'] / (features_df['customer_tenure'] / 30)
        )
        
        features_df['purchase_frequency'] = features_df['purchase_frequency'].replace(
            [np.inf, -np.inf], 1
        )
        
        return features_df

    def create_target_variable(
        self, 
        features_df: pd.DataFrame, 
        threshold_days: int = 90
    ) -> pd.DataFrame:
        features_df = features_df.copy()
        features_df['will_churn'] = (
            features_df['days_since_last'] > threshold_days
        ).astype(int)
        return features_df

    def prepare_model_inputs(
        self, 
        features_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from sklearn.model_selection import train_test_split
        
        feature_cols = [
            'order_count', 'total_spent', 'avg_spent', 'spent_std',
            'avg_review', 'review_count', 'avg_freight',
            'avg_installments', 'unique_categories',
            'customer_tenure', 'purchase_frequency'
        ]
        
        self.feature_columns = feature_cols
        
        X = features_df[feature_cols].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        y = features_df['will_churn']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y.values,
            test_size=self.config.get('test_size', 0.2),
            random_state=self.config.get('random_state', 42),
            stratify=y
        )
        
        return X_train, X_test, y_train, y_test

    def get_feature_names(self) -> list:
        return self.feature_columns

    def run_full_feature_engineering(
        self, 
        df: pd.DataFrame,
        churn_threshold_days: int = 90
    ) -> pd.DataFrame:
        features_df = self.create_base_features(df)
        features_df = self.create_temporal_features(features_df)
        features_df = self.create_target_variable(features_df, churn_threshold_days)
        return features_df
