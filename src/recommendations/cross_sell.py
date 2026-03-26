import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class CrossSellAnalyzer:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.affinity_matrix = None

    def calculate_category_affinity(self, df: pd.DataFrame) -> pd.DataFrame:
        customer_categories = df.groupby('customer_unique_id')['product_category_name_english'].apply(
            lambda x: list(x.dropna().unique())
        ).reset_index()
        
        category_counts = df['product_category_name_english'].value_counts()
        
        all_categories = category_counts.index.tolist()
        
        affinity_data = []
        
        for _, row in customer_categories.iterrows():
            categories = row['product_category_name_english']
            if len(categories) > 1:
                for i, cat1 in enumerate(categories):
                    for cat2 in categories[i+1:]:
                        affinity_data.append({
                            'category_1': cat1,
                            'category_2': cat2,
                            'customer_unique_id': row['customer_unique_id']
                        })
        
        if len(affinity_data) > 0:
            affinity_df = pd.DataFrame(affinity_data)
            affinity_counts = affinity_df.groupby(['category_1', 'category_2']).size().reset_index(name='co_occurrence')
            
            for cat_col in ['category_1', 'category_2']:
                affinity_counts = affinity_counts.merge(
                    category_counts.reset_index().rename(columns={'product_category_name_english': cat_col, 'count': f'{cat_col}_count'}),
                    on=cat_col,
                    how='left'
                )
            
            affinity_counts['affinity_score'] = (
                affinity_counts['co_occurrence'] / 
                (np.sqrt(affinity_counts['category_1_count']) * np.sqrt(affinity_counts['category_2_count']))
            )
            
            affinity_counts = affinity_counts.sort_values('affinity_score', ascending=False)
            
            self.affinity_matrix = affinity_counts
            return affinity_counts
        
        return pd.DataFrame()

    def get_co_occurrence_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        customer_categories = df.groupby('customer_unique_id')['product_category_name_english'].apply(
            lambda x: list(x.dropna().unique())
        )
        
        all_categories = sorted(df['product_category_name_english'].dropna().unique())
        n_categories = len(all_categories)
        co_matrix = pd.DataFrame(0, index=all_categories, columns=all_categories)
        
        for categories in customer_categories:
            unique_cats = list(set(categories))
            for i, cat1 in enumerate(unique_cats):
                for cat2 in unique_cats[i+1:]:
                    co_matrix.loc[cat1, cat2] += 1
                    co_matrix.loc[cat2, cat1] += 1
        
        return co_matrix

    def recommend_for_segment(
        self, 
        segment: str,
        comprehensive_df: pd.DataFrame,
        n: int = 5
    ) -> List[str]:
        if 'value_tier' in comprehensive_df.columns:
            segment_customers = comprehensive_df[comprehensive_df['value_tier'] == segment]
        elif 'persona' in comprehensive_df.columns:
            segment_customers = comprehensive_df[comprehensive_df['persona'] == segment]
        else:
            segment_customers = comprehensive_df
        
        if 'unique_categories' in segment_customers.columns:
            avg_diversity = segment_customers['unique_categories'].mean()
        else:
            avg_diversity = 1
        
        if 'total_spent' in segment_customers.columns:
            avg_value = segment_customers['total_spent'].mean()
        else:
            avg_value = 0
        
        return {
            'segment': segment,
            'customer_count': len(segment_customers),
            'avg_category_diversity': avg_diversity,
            'avg_customer_value': avg_value
        }

    def get_segment_category_preferences(
        self,
        df: pd.DataFrame,
        segment_df: pd.DataFrame,
        segment_col: str = 'value_tier'
    ) -> pd.DataFrame:
        merged = df.merge(
            segment_df[['customer_unique_id', segment_col]],
            on='customer_unique_id',
            how='left'
        )
        
        preferences = merged.groupby([segment_col, 'product_category_name_english']).agg({
            'payment_value': 'sum',
            'customer_unique_id': 'nunique'
        }).reset_index()
        
        preferences.columns = [segment_col, 'category', 'total_revenue', 'unique_customers']
        
        preferences = preferences.sort_values([segment_col, 'total_revenue'], ascending=[True, False])
        
        return preferences

    def get_top_cross_sell_opportunities(
        self,
        df: pd.DataFrame,
        n: int = 10
    ) -> pd.DataFrame:
        affinity = self.calculate_category_affinity(df)
        
        if len(affinity) > 0:
            return affinity.head(n)
        return pd.DataFrame()

    def identify_upsell_candidates(
        self,
        comprehensive_df: pd.DataFrame,
        percentile_threshold: float = 50
    ) -> pd.DataFrame:
        if 'avg_order_value' not in comprehensive_df.columns:
            return pd.DataFrame()
        
        threshold = comprehensive_df['avg_order_value'].quantile(percentile_threshold / 100)
        
        candidates = comprehensive_df[
            comprehensive_df['avg_order_value'] >= threshold
        ].copy()
        
        candidates['upsell_potential'] = (
            candidates['avg_order_value'] / comprehensive_df['avg_order_value'].max()
        )
        
        return candidates.sort_values('upsell_potential', ascending=False)

    def get_recommendations_for_customer(
        self,
        customer_id: str,
        df: pd.DataFrame,
        n: int = 3
    ) -> List[str]:
        customer_purchases = df[df['customer_unique_id'] == customer_id]['product_category_name_english'].tolist()
        
        if len(customer_purchases) == 0:
            return []
        
        affinity = self.calculate_category_affinity(df)
        
        recommendations = []
        for _, row in affinity.iterrows():
            if row['category_1'] in customer_purchases and row['category_2'] not in customer_purchases:
                recommendations.append(row['category_2'])
            elif row['category_2'] in customer_purchases and row['category_1'] not in customer_purchases:
                recommendations.append(row['category_1'])
            
            if len(set(recommendations)) >= n:
                break
        
        return list(set(recommendations))[:n]

    def run_full_analysis(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        affinity_df = self.calculate_category_affinity(df)
        co_matrix = self.get_co_occurrence_matrix(df)
        
        return affinity_df, co_matrix
