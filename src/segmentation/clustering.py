import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from typing import Dict, Tuple, Optional


class PersonaClusterer:
    def __init__(
        self, 
        n_clusters: int = 6, 
        random_state: int = 42,
        config: Dict = None
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.config = config or {}
        self.model = None
        self.scaler = None
        self.feature_columns = None

    def prepare_features(
        self, 
        comprehensive_df: pd.DataFrame
    ) -> Tuple[np.ndarray, list]:
        feature_cols = [
            'recency', 'frequency', 'monetary',
            'r_score', 'f_score', 'm_score',
            'total_spent', 'avg_order_value',
            'avg_review_score', 'avg_installments',
            'unique_categories', 'order_count'
        ]
        
        available_cols = [col for col in feature_cols if col in comprehensive_df.columns]
        
        for col in available_cols:
            if comprehensive_df[col].dtype == 'category':
                comprehensive_df[col] = comprehensive_df[col].astype(float)
        
        X = comprehensive_df[available_cols].values
        
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
        
        self.feature_columns = available_cols
        return X, available_cols

    def scale_features(self, X: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled, self.scaler

    def fit_predict(self, X_scaled: np.ndarray) -> np.ndarray:
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        labels = self.model.fit_predict(X_scaled)
        return labels

    def name_clusters(
        self, 
        cluster_centers: np.ndarray, 
        scaler: StandardScaler = None
    ) -> Dict[int, str]:
        if scaler is not None:
            centers_original = scaler.inverse_transform(cluster_centers)
        else:
            centers_original = cluster_centers
        
        persona_names = {}
        
        for i, center in enumerate(centers_original):
            recency_idx = self.feature_columns.index('recency') if 'recency' in self.feature_columns else 0
            monetary_idx = self.feature_columns.index('monetary') if 'monetary' in self.feature_columns else 2
            frequency_idx = self.feature_columns.index('frequency') if 'frequency' in self.feature_columns else 1
            
            recency = center[recency_idx]
            monetary = center[monetary_idx]
            frequency = center[frequency_idx]
            
            if monetary > centers_original[:, monetary_idx].mean():
                if recency < centers_original[:, recency_idx].mean():
                    persona_names[i] = 'High_Value_Active'
                else:
                    persona_names[i] = 'High_Value_At_Risk'
            else:
                if frequency > centers_original[:, frequency_idx].mean():
                    if recency < centers_original[:, recency_idx].mean():
                        persona_names[i] = 'Loyal_Budget'
                    else:
                        persona_names[i] = 'Former_Budget'
                else:
                    if recency < centers_original[:, recency_idx].mean():
                        persona_names[i] = 'New_Potential'
                    else:
                        persona_names[i] = 'One_Time_Buyer'
        
        return persona_names

    def get_cluster_summary(
        self, 
        df: pd.DataFrame, 
        labels: np.ndarray
    ) -> pd.DataFrame:
        df = df.copy()
        df['cluster'] = labels
        
        summary = df.groupby('cluster').agg({
            'customer_unique_id': 'count',
            'recency': 'mean',
            'frequency': 'mean',
            'monetary': ['mean', 'sum'],
        }).round(2)
        
        summary.columns = [
            'customer_count',
            'avg_recency',
            'avg_frequency',
            'avg_monetary',
            'total_monetary'
        ]
        
        summary['pct_customers'] = (
            summary['customer_count'] / summary['customer_count'].sum() * 100
        ).round(2)
        
        return summary

    def run_full_clustering(
        self, 
        comprehensive_df: pd.DataFrame
    ) -> Tuple[np.ndarray, Dict[int, str]]:
        X, feature_cols = self.prepare_features(comprehensive_df)
        X_scaled, scaler = self.scale_features(X)
        labels = self.fit_predict(X_scaled)
        persona_names = self.name_clusters(self.model.cluster_centers_, scaler)
        
        return labels, persona_names

    def get_inertia(self) -> Optional[float]:
        if self.model is not None:
            return self.model.inertia_
        return None
