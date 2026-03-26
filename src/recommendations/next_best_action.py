import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class NextBestAction:
    def __init__(
        self, 
        segment_profiles: pd.DataFrame = None,
        recommendations: pd.DataFrame = None,
        config: Dict = None
    ):
        self.segment_profiles = segment_profiles
        self.recommendations = recommendations
        self.config = config or {}

    def predict_nba(
        self,
        customer_id: str,
        segment: str,
        purchase_history: List[str],
        n: int = 3
    ) -> Dict:
        if self.recommendations is not None and len(self.recommendations) > 0:
            segment_recs = self.recommendations[
                self.recommendations.get('segment', '') == segment
            ] if 'segment' in self.recommendations.columns else self.recommendations
            
            if len(segment_recs) > 0:
                top_products = segment_recs.head(n)
                return {
                    'customer_id': customer_id,
                    'segment': segment,
                    'recommendations': top_products['consequent'].tolist() if 'consequent' in top_products.columns else [],
                    'confidence': top_products['confidence'].tolist() if 'confidence' in top_products.columns else []
                }
        
        return {
            'customer_id': customer_id,
            'segment': segment,
            'recommendations': [],
            'confidence': []
        }

    def batch_predict_nba(
        self,
        df: pd.DataFrame,
        segment_col: str = 'value_tier',
        n: int = 3
    ) -> pd.DataFrame:
        results = []
        
        for _, row in df.iterrows():
            customer_id = row['customer_unique_id']
            segment = row.get(segment_col, 'Unknown')
            
            nba_result = self.predict_nba(customer_id, segment, [], n)
            
            recs = nba_result['recommendations']
            confs = nba_result['confidence']
            
            result = {
                'customer_unique_id': customer_id,
                'segment': segment,
                'rec_1': recs[0] if len(recs) > 0 else None,
                'rec_2': recs[1] if len(recs) > 1 else None,
                'rec_3': recs[2] if len(recs) > 2 else None,
                'confidence_1': confs[0] if len(confs) > 0 else None,
                'confidence_2': confs[1] if len(confs) > 1 else None,
                'confidence_3': confs[2] if len(confs) > 2 else None,
            }
            
            results.append(result)
        
        return pd.DataFrame(results)

    def get_segment_action_map(self) -> Dict[str, List[str]]:
        return {
            'Platinum': [
                'Offer VIP loyalty program upgrade',
                'Provide exclusive early access to new products',
                'Personal shopper consultation',
                'Premium gift wrapping and fast shipping'
            ],
            'Gold': [
                'Offer loyalty points bonus',
                'Provide personalized product recommendations',
                'Invite to customer appreciation events',
                'Offer bundle deals'
            ],
            'Silver': [
                'Send targeted promotions',
                'Offer category-specific discounts',
                'Provide cross-sell recommendations',
                'Encourage product reviews'
            ],
            'Bronze': [
                'Send re-engagement campaigns',
                'Offer first-time buyer incentives',
                'Provide educational content',
                'Suggest popular products'
            ],
            'High_Value_Active': [
                'Priority customer support',
                'Exclusive product previews',
                'Loyalty tier upgrade offer',
                'Personalized thank you notes'
            ],
            'High_Value_At_Risk': [
                'Win-back discount offer (25-30%)',
                'Personalized outreach call',
                'Survey to understand dissatisfaction',
                'Free shipping on next order'
            ],
            'Loyal_Budget': [
                'Volume discount offers',
                'Bundle deals',
                'Referral bonus program',
                'Seasonal promotions'
            ],
            'Former_Budget': [
                'Re-engagement email series',
                'Limited time offers',
                'New product announcements',
                'Customer feedback request'
            ],
            'New_Potential': [
                'Welcome email series',
                'Second purchase discount',
                'Product education content',
                'Category exploration suggestions'
            ],
            'One_Time_Buyer': [
                'Re-engagement campaign',
                'Complementary product suggestions',
                'Review request',
                'Newsletter signup'
            ]
        }

    def get_action_for_customer(
        self,
        customer_data: pd.Series,
        segment_col: str = 'value_tier'
    ) -> Dict:
        segment = customer_data.get(segment_col, 'Bronze')
        action_map = self.get_segment_action_map()
        
        actions = action_map.get(segment, action_map.get('Bronze', []))
        
        if 'risk_level' in customer_data.index:
            risk = customer_data['risk_level']
            if risk in ['High', 'Very High']:
                actions = [a for a in actions if 'win-back' in a.lower() or 'discount' in a.lower() or 'outreach' in a.lower()]
        
        return {
            'customer_id': customer_data.get('customer_unique_id'),
            'segment': segment,
            'recommended_actions': actions[:3],
            'priority': 'High' if customer_data.get('risk_level') in ['High', 'Very High'] else 'Normal'
        }

    def prioritize_actions(
        self,
        df: pd.DataFrame,
        segment_col: str = 'value_tier',
        value_col: str = 'total_spent',
        risk_col: str = 'risk_level'
    ) -> pd.DataFrame:
        df = df.copy()
        
        priority_map = {
            'Very High': 1,
            'High': 2,
            'Medium': 3,
            'Low': 4,
            'Very Low': 5
        }
        
        if risk_col in df.columns:
            df['risk_priority'] = df[risk_col].map(priority_map).fillna(3)
        else:
            df['risk_priority'] = 3
        
        if value_col in df.columns:
            df['value_rank'] = df[value_col].rank(pct=True)
        else:
            df['value_rank'] = 0.5
        
        df['action_priority'] = (
            df['risk_priority'] * 0.6 + 
            (1 - df['value_rank']) * 0.4
        )
        
        df = df.sort_values('action_priority')
        
        return df

    def generate_action_report(
        self,
        df: pd.DataFrame,
        segment_col: str = 'value_tier'
    ) -> pd.DataFrame:
        action_map = self.get_segment_action_map()
        
        report_data = []
        
        for segment in df[segment_col].unique():
            segment_customers = df[df[segment_col] == segment]
            
            report_data.append({
                'segment': segment,
                'customer_count': len(segment_customers),
                'avg_value': segment_customers.get('total_spent', pd.Series([0])).mean(),
                'top_actions': action_map.get(segment, [])[:3]
            })
        
        return pd.DataFrame(report_data)
