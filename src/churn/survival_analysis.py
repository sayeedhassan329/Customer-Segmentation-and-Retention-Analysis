import pandas as pd
import numpy as np
from typing import Dict, Optional
from lifelines import KaplanMeierFitter, CoxPHFitter


class SurvivalAnalyzer:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.kmf = None
        self.cph = None

    def prepare_survival_data(
        self, 
        df: pd.DataFrame,
        churn_threshold_days: int = 90
    ) -> pd.DataFrame:
        survival = df.groupby('customer_unique_id').agg({
            'order_purchase_timestamp': ['min', 'max'],
            'payment_value': 'sum',
            'review_score': 'mean',
            'order_id': 'nunique'
        }).reset_index()
        
        survival.columns = [
            'customer_unique_id',
            'first_purchase',
            'last_purchase',
            'total_spent',
            'avg_review',
            'order_count'
        ]
        
        survival['first_purchase'] = pd.to_datetime(survival['first_purchase'])
        survival['last_purchase'] = pd.to_datetime(survival['last_purchase'])
        
        reference_date = survival['last_purchase'].max()
        survival['duration'] = (
            reference_date - survival['first_purchase']
        ).dt.days
        
        survival['duration'] = survival['duration'].replace(0, 1)
        
        survival['churned'] = (
            (reference_date - survival['last_purchase']).dt.days > churn_threshold_days
        ).astype(int)
        
        return survival

    def fit_kaplan_meier(
        self, 
        survival_df: pd.DataFrame,
        duration_col: str = 'duration',
        event_col: str = 'churned'
    ) -> KaplanMeierFitter:
        self.kmf = KaplanMeierFitter()
        self.kmf.fit(
            survival_df[duration_col],
            survival_df[event_col],
            label='Survival Probability'
        )
        return self.kmf

    def fit_cox_model(
        self, 
        survival_df: pd.DataFrame,
        duration_col: str = 'duration',
        event_col: str = 'churned',
        covariates: list = None
    ) -> CoxPHFitter:
        if covariates is None:
            covariates = ['total_spent', 'avg_review', 'order_count']
        
        available_covariates = [col for col in covariates if col in survival_df.columns]
        
        cph_data = survival_df[[duration_col, event_col] + available_covariates].copy()
        
        self.cph = CoxPHFitter()
        self.cph.fit(
            cph_data,
            duration_col=duration_col,
            event_col=event_col
        )
        
        return self.cph

    def get_survival_probability(
        self, 
        timeline: int
    ) -> float:
        if self.kmf is None:
            raise ValueError("Kaplan-Meier model not fitted.")
        
        survival_prob = self.kmf.predict(timeline)
        return survival_prob

    def get_survival_at_timepoints(
        self, 
        timepoints: list
    ) -> pd.DataFrame:
        if self.kmf is None:
            raise ValueError("Kaplan-Meier model not fitted.")
        
        survival_probs = {
            'timeline': timepoints,
            'survival_probability': [self.kmf.predict(t) for t in timepoints]
        }
        
        return pd.DataFrame(survival_probs)

    def get_hazard_ratios(self) -> pd.DataFrame:
        if self.cph is None:
            raise ValueError("Cox model not fitted.")
        
        summary = self.cph.summary
        summary['hazard_ratio'] = np.exp(summary['coef'])
        
        return summary[['coef', 'hazard_ratio', 'p']]

    def get_median_survival_time(self) -> Optional[float]:
        if self.kmf is None:
            raise ValueError("Kaplan-Meier model not fitted.")
        
        median = self.kmf.median_survival_time_
        return median if not np.isinf(median) else None

    def get_survival_summary(self) -> Dict:
        if self.kmf is None:
            raise ValueError("Kaplan-Meier model not fitted.")
        
        summary = {
            'median_survival_days': self.get_median_survival_time(),
            'survival_at_30_days': self.get_survival_probability(30),
            'survival_at_90_days': self.get_survival_probability(90),
            'survival_at_180_days': self.get_survival_probability(180),
            'survival_at_365_days': self.get_survival_probability(365),
        }
        
        return summary

    def run_full_analysis(
        self, 
        df: pd.DataFrame,
        churn_threshold_days: int = 90
    ) -> Tuple[pd.DataFrame, KaplanMeierFitter, Optional[CoxPHFitter]]:
        survival_df = self.prepare_survival_data(df, churn_threshold_days)
        kmf = self.fit_kaplan_meier(survival_df)
        
        try:
            cph = self.fit_cox_model(survival_df)
        except Exception as e:
            print(f"Warning: Cox model fitting failed: {e}")
            cph = None
        
        return survival_df, kmf, cph


from typing import Tuple
