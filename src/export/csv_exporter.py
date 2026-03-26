import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


class CSVExporter:
    def __init__(self, anonymizer=None):
        self.anonymizer = anonymizer
        self.export_log = []

    def _ensure_dir(self, filepath: str) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    def _log_export(self, filepath: str, row_count: int, columns: list) -> None:
        self.export_log.append({
            'timestamp': datetime.now().isoformat(),
            'file': filepath,
            'rows': row_count,
            'columns': len(columns)
        })

    def export_customer_segments(
        self, 
        comprehensive_df: pd.DataFrame, 
        filepath: str
    ) -> str:
        self._ensure_dir(filepath)
        
        export_cols = [
            'customer_unique_id',
            'recency', 'frequency', 'monetary',
            'r_score', 'f_score', 'm_score', 'rfm_total',
            'value_tier',
            'persona_cluster', 'persona',
            'journey_stage',
            'behavioral_profile',
            'satisfaction_level',
            'payment_behavior',
            'customer_state', 'customer_city'
        ]
        
        available_cols = [col for col in export_cols if col in comprehensive_df.columns]
        export_df = comprehensive_df[available_cols].copy()
        
        if self.anonymizer and 'customer_unique_id' in export_df.columns:
            export_df['customer_unique_id'] = export_df['customer_unique_id'].apply(
                self.anonymizer.anonymize_customer_id
            )
        
        export_df.to_csv(filepath, index=False)
        self._log_export(filepath, len(export_df), export_df.columns.tolist())
        
        print(f"Exported {len(export_df):,} customer segments to {filepath}")
        return filepath

    def export_churn_predictions(
        self, 
        churn_df: pd.DataFrame, 
        filepath: str
    ) -> str:
        self._ensure_dir(filepath)
        
        export_cols = [
            'customer_unique_id',
            'churn_probability',
            'risk_level',
            'days_since_last',
            'first_purchase',
            'last_purchase',
            'order_count',
            'total_spent',
            'avg_review',
            'customer_tenure',
            'purchase_frequency'
        ]
        
        available_cols = [col for col in export_cols if col in churn_df.columns]
        export_df = churn_df[available_cols].copy()
        
        if self.anonymizer and 'customer_unique_id' in export_df.columns:
            export_df['customer_unique_id'] = export_df['customer_unique_id'].apply(
                self.anonymizer.anonymize_customer_id
            )
        
        for col in ['first_purchase', 'last_purchase']:
            if col in export_df.columns:
                export_df[col] = export_df[col].astype(str)
        
        export_df.to_csv(filepath, index=False)
        self._log_export(filepath, len(export_df), export_df.columns.tolist())
        
        print(f"Exported {len(export_df):,} churn predictions to {filepath}")
        return filepath

    def export_at_risk_customers(
        self,
        churn_df: pd.DataFrame,
        rfm_df: pd.DataFrame,
        filepath: str,
        risk_levels: list = None,
        value_tiers: list = None
    ) -> str:
        self._ensure_dir(filepath)
        
        if risk_levels is None:
            risk_levels = ['High', 'Very High']
        if value_tiers is None:
            value_tiers = ['Gold', 'Platinum']
        
        merged = churn_df.merge(
            rfm_df[['customer_unique_id', 'value_tier', 'monetary']],
            on='customer_unique_id',
            how='left'
        )
        
        at_risk = merged[
            (merged['risk_level'].isin(risk_levels)) &
            (merged['value_tier'].isin(value_tiers))
        ].copy()
        
        priority_score = (
            at_risk['churn_probability'].fillna(0) * 0.5 +
            at_risk['monetary'].rank(pct=True) * 0.5
        )
        at_risk['priority_score'] = priority_score
        
        at_risk['recommended_action'] = at_risk['risk_level'].apply(
            lambda x: 'Immediate outreach' if x == 'Very High' else 'Targeted campaign'
        )
        
        export_cols = [
            'customer_unique_id',
            'value_tier',
            'churn_probability',
            'risk_level',
            'days_since_last',
            'total_spent',
            'monetary',
            'last_purchase',
            'priority_score',
            'recommended_action'
        ]
        
        available_cols = [col for col in export_cols if col in at_risk.columns]
        export_df = at_risk[available_cols].sort_values('priority_score', ascending=False)
        
        if self.anonymizer and 'customer_unique_id' in export_df.columns:
            export_df['customer_unique_id'] = export_df['customer_unique_id'].apply(
                self.anonymizer.anonymize_customer_id
            )
        
        for col in ['last_purchase']:
            if col in export_df.columns:
                export_df[col] = export_df[col].astype(str)
        
        export_df.to_csv(filepath, index=False)
        self._log_export(filepath, len(export_df), export_df.columns.tolist())
        
        print(f"Exported {len(export_df):,} at-risk high-value customers to {filepath}")
        return filepath

    def export_product_recommendations(
        self,
        recommendations_df: pd.DataFrame,
        filepath: str
    ) -> str:
        self._ensure_dir(filepath)
        
        export_df = recommendations_df.copy()
        
        if self.anonymizer and 'customer_unique_id' in export_df.columns:
            export_df['customer_unique_id'] = export_df['customer_unique_id'].apply(
                self.anonymizer.anonymize_customer_id
            )
        
        export_df.to_csv(filepath, index=False)
        self._log_export(filepath, len(export_df), export_df.columns.tolist())
        
        print(f"Exported {len(export_df):,} product recommendations to {filepath}")
        return filepath

    def export_executive_metrics(self, metrics: dict, filepath: str) -> str:
        self._ensure_dir(filepath)
        
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(filepath, index=False)
        self._log_export(filepath, 1, metrics_df.columns.tolist())
        
        print(f"Exported executive metrics to {filepath}")
        return filepath

    def export_all(
        self, 
        data_dict: dict, 
        output_dir: str
    ) -> Dict[str, str]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        exported_files = {}
        
        if 'comprehensive' in data_dict:
            exported_files['segments'] = self.export_customer_segments(
                data_dict['comprehensive'],
                output_dir / 'customer_segments_final.csv'
            )
        
        if 'churn' in data_dict:
            exported_files['churn_predictions'] = self.export_churn_predictions(
                data_dict['churn'],
                output_dir / 'churn_predictions.csv'
            )
        
        if 'comprehensive' in data_dict and 'churn' in data_dict:
            exported_files['at_risk'] = self.export_at_risk_customers(
                data_dict['churn'],
                data_dict['comprehensive'],
                output_dir / 'at_risk_customers_priority.csv'
            )
        
        if 'recommendations' in data_dict:
            exported_files['recommendations'] = self.export_product_recommendations(
                data_dict['recommendations'],
                output_dir / 'product_recommendations.csv'
            )
        
        if 'metrics' in data_dict:
            exported_files['metrics'] = self.export_executive_metrics(
                data_dict['metrics'],
                output_dir / 'executive_metrics.csv'
            )
        
        return exported_files

    def get_export_summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.export_log)
