import pandas as pd
import numpy as np
from itertools import combinations
from collections import Counter
from typing import Dict, List, Tuple


class MarketBasketAnalyzer:
    def __init__(self, config: Dict = None):
        self.config = config or {
            'min_support': 0.01,
            'min_confidence': 0.3,
            'min_lift': 1.0
        }
        self.rules = None
        self.frequent_itemsets = None

    def prepare_basket_data(self, df: pd.DataFrame) -> pd.DataFrame:
        basket = df.groupby(['customer_unique_id', 'product_category_name_english']).size().unstack(fill_value=0)
        basket_encoded = basket.applymap(lambda x: 1 if x > 0 else 0)
        return basket_encoded

    def calculate_support(
        self, 
        basket_df: pd.DataFrame, 
        itemset: tuple
    ) -> float:
        if len(itemset) == 1:
            return basket_df[itemset[0]].sum() / len(basket_df)
        else:
            mask = basket_df[list(itemset)].all(axis=1)
            return mask.sum() / len(basket_df)

    def find_frequent_itemsets(
        self, 
        basket_df: pd.DataFrame,
        min_support: float = 0.01,
        max_itemset_size: int = 3
    ) -> Dict[tuple, float]:
        items = basket_df.columns.tolist()
        frequent_itemsets = {}
        
        for item in items:
            support = self.calculate_support(basket_df, (item,))
            if support >= min_support:
                frequent_itemsets[(item,)] = support
        
        if max_itemset_size >= 2:
            for combo in combinations(items, 2):
                support = self.calculate_support(basket_df, combo)
                if support >= min_support:
                    frequent_itemsets[combo] = support
        
        if max_itemset_size >= 3:
            for combo in combinations(items, 3):
                support = self.calculate_support(basket_df, combo)
                if support >= min_support:
                    frequent_itemsets[combo] = support
        
        self.frequent_itemsets = frequent_itemsets
        return frequent_itemsets

    def generate_association_rules(
        self,
        basket_df: pd.DataFrame,
        min_support: float = 0.01,
        min_confidence: float = 0.3,
        min_lift: float = 1.0
    ) -> pd.DataFrame:
        frequent_itemsets = self.find_frequent_itemsets(basket_df, min_support)
        
        rules = []
        
        for itemset, support in frequent_itemsets.items():
            if len(itemset) >= 2:
                for i in range(1, len(itemset)):
                    for antecedent in combinations(itemset, i):
                        consequent = tuple(item for item in itemset if item not in antecedent)
                        
                        if len(consequent) > 0:
                            antecedent_support = self.calculate_support(basket_df, antecedent)
                            confidence = support / antecedent_support if antecedent_support > 0 else 0
                            
                            consequent_support = self.calculate_support(basket_df, consequent)
                            lift = confidence / consequent_support if consequent_support > 0 else 0
                            
                            if confidence >= min_confidence and lift >= min_lift:
                                rules.append({
                                    'antecedent': ', '.join(antecedent),
                                    'consequent': ', '.join(consequent),
                                    'support': round(support, 4),
                                    'confidence': round(confidence, 4),
                                    'lift': round(lift, 4)
                                })
        
        rules_df = pd.DataFrame(rules)
        
        if len(rules_df) > 0:
            rules_df = rules_df.sort_values('lift', ascending=False)
        
        self.rules = rules_df
        return rules_df

    def get_top_rules(
        self, 
        n: int = 10,
        metric: str = 'lift'
    ) -> pd.DataFrame:
        if self.rules is None:
            raise ValueError("No rules generated. Call generate_association_rules() first.")
        
        return self.rules.nlargest(n, metric)

    def recommend_products(
        self, 
        product: str, 
        n: int = 3
    ) -> List[Tuple[str, float]]:
        if self.rules is None:
            raise ValueError("No rules generated. Call generate_association_rules() first.")
        
        matching_rules = self.rules[self.rules['antecedent'].str.contains(product, case=False, na=False)]
        
        recommendations = []
        for _, rule in matching_rules.head(n).iterrows():
            recommendations.append((rule['consequent'], rule['confidence']))
        
        return recommendations

    def get_category_co_occurrence(self, df: pd.DataFrame) -> pd.DataFrame:
        customer_categories = df.groupby('customer_unique_id')['product_category_name_english'].apply(list)
        
        co_occurrence = Counter()
        for categories in customer_categories:
            unique_categories = list(set(categories))
            for pair in combinations(sorted(unique_categories), 2):
                co_occurrence[pair] += 1
        
        co_occur_df = pd.DataFrame([
            {'category_1': pair[0], 'category_2': pair[1], 'count': count}
            for pair, count in co_occurrence.items()
        ])
        
        if len(co_occur_df) > 0:
            co_occur_df = co_occur_df.sort_values('count', ascending=False)
        
        return co_occur_df

    def run_full_analysis(
        self, 
        df: pd.DataFrame,
        min_support: float = 0.01,
        min_confidence: float = 0.3
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        basket_df = self.prepare_basket_data(df)
        rules_df = self.generate_association_rules(
            basket_df, 
            min_support=min_support,
            min_confidence=min_confidence
        )
        co_occurrence_df = self.get_category_co_occurrence(df)
        
        return rules_df, co_occurrence_df
