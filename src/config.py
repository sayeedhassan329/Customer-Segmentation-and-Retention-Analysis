CONFIG = {
    'data': {
        'input_file': 'olist_full_dataset.csv',
        'churn_threshold_days': 90,
        'clv_projection_months': 12,
    },
    'rfm': {
        'recency_bins': 5,
        'frequency_bins': 5,
        'monetary_bins': 5,
        'value_tiers': ['Bronze', 'Silver', 'Gold', 'Platinum'],
    },
    'churn_model': {
        'test_size': 0.2,
        'random_state': 42,
        'n_estimators': 100,
    },
    'clustering': {
        'n_clusters': 6,
        'random_state': 42,
    },
    'anonymization': {
        'salt': 'csra_secure_salt_2024',
        'hash_length': 16,
    },
    'export_paths': {
        'csv': 'exports/csv/',
        'static_viz': 'exports/visualizations/static/',
        'interactive_viz': 'exports/visualizations/interactive/',
        'reports': 'exports/reports/',
        'models': 'models/',
    },
}
