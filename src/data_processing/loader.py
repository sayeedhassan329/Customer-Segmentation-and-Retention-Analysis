import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


REQUIRED_COLUMNS = [
    'customer_unique_id',
    'order_id',
    'order_purchase_timestamp',
    'payment_value',
    'review_score',
    'product_category_name_english',
    'customer_state',
    'customer_city',
    'freight_value',
    'payment_installments',
]


def load_raw_data(filepath: str) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df):,} rows from {filepath}")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    df['order_purchase_timestamp'] = pd.to_datetime(
        df['order_purchase_timestamp'], 
        errors='coerce'
    )
    
    numeric_cols = ['payment_value', 'review_score', 'freight_value', 'payment_installments']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna(subset=['customer_unique_id', 'order_purchase_timestamp'])
    
    df = df.sort_values('order_purchase_timestamp').reset_index(drop=True)
    
    print(f"Preprocessed data: {len(df):,} rows, {len(df.columns)} columns")
    return df


def validate_data(df: pd.DataFrame) -> bool:
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        print(f"Missing required columns: {missing_cols}")
        return False
    
    null_check = df[REQUIRED_COLUMNS].isnull().sum()
    if null_check.any():
        print(f"Null values found in required columns:\n{null_check[null_check > 0]}")
        return False
    
    return True


def get_data_summary(df: pd.DataFrame) -> dict:
    return {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'unique_customers': df['customer_unique_id'].nunique(),
        'unique_orders': df['order_id'].nunique(),
        'date_range': (
            df['order_purchase_timestamp'].min(),
            df['order_purchase_timestamp'].max()
        ),
        'total_revenue': df['payment_value'].sum(),
        'avg_order_value': df['payment_value'].mean(),
        'null_counts': df.isnull().sum().to_dict(),
    }
