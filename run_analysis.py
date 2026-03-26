#!/usr/bin/env python3
"""
Customer Segmentation & Retention Analysis Pipeline
Main execution script that runs the complete analysis from scratch.
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from src.config import CONFIG
from src.data_processing.loader import load_raw_data, preprocess_data, validate_data
from src.data_processing.anonymizer import Anonymizer
from src.segmentation.rfm import RFMAnalyzer
from src.segmentation.behavioral import BehavioralSegmenter
from src.segmentation.geographic import GeographicSegmenter
from src.segmentation.clustering import PersonaClusterer
from src.churn.features import ChurnFeatureEngineer
from src.churn.model import ChurnModel
from src.churn.survival_analysis import SurvivalAnalyzer
from src.churn.risk_scoring import RiskScorer
from src.recommendations.market_basket import MarketBasketAnalyzer
from src.recommendations.cross_sell import CrossSellAnalyzer
from src.recommendations.next_best_action import NextBestAction
from src.visualization import static_plots as sp
from src.visualization import interactive_plots as ip
from src.export.csv_exporter import CSVExporter
from src.export.report_generator import ReportGenerator


def print_header(title):
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def print_step(step_num, total, message):
    print(f"\n[{step_num}/{total}] {message}")


def combine_segmentations(rfm_df, behavior_df, geo_df):
    comprehensive = rfm_df.copy()
    
    behavior_cols = [col for col in behavior_df.columns if col not in ['customer_unique_id', 'recency', 'frequency', 'monetary']]
    comprehensive = comprehensive.merge(
        behavior_df[['customer_unique_id'] + behavior_cols],
        on='customer_unique_id',
        how='left'
    )
    
    geo_cols = [col for col in geo_df.columns if col not in ['customer_unique_id', 'recency', 'frequency', 'monetary', 'total_spent', 'order_count']]
    comprehensive = comprehensive.merge(
        geo_df[['customer_unique_id'] + geo_cols],
        on='customer_unique_id',
        how='left'
    )
    
    return comprehensive


def main():
    print_header("CUSTOMER SEGMENTATION & RETENTION ANALYSIS PIPELINE")
    
    TOTAL_STEPS = 14
    
    print_step(1, TOTAL_STEPS, "Loading and preprocessing data...")
    df = load_raw_data(CONFIG['data']['input_file'])
    df = preprocess_data(df)
    
    if not validate_data(df):
        print("ERROR: Data validation failed!")
        sys.exit(1)
    
    print(f"   Loaded {len(df):,} records")
    
    print_step(2, TOTAL_STEPS, "Initializing anonymization...")
    anonymizer = Anonymizer(
        salt=CONFIG['anonymization']['salt'],
        hash_length=CONFIG['anonymization']['hash_length']
    )
    print("   Anonymizer initialized")
    
    print_step(3, TOTAL_STEPS, "Running RFM segmentation...")
    rfm_analyzer = RFMAnalyzer(CONFIG['rfm'])
    rfm_df = rfm_analyzer.run_full_analysis(df)
    print(f"   Segmented {len(rfm_df):,} customers")
    
    rfm_summary = rfm_analyzer.get_segment_summary(rfm_df)
    print("\n   RFM Segment Summary:")
    print(rfm_summary.to_string(index=True))
    
    print_step(4, TOTAL_STEPS, "Running behavioral segmentation...")
    behavioral_segmenter = BehavioralSegmenter()
    behavior_df = behavioral_segmenter.run_full_analysis(df)
    print(f"   Analyzed {len(behavior_df):,} behavioral profiles")
    
    print_step(5, TOTAL_STEPS, "Running geographic segmentation...")
    geo_segmenter = GeographicSegmenter()
    geo_df = geo_segmenter.run_full_analysis(df)
    print(f"   Mapped {len(geo_df):,} customer locations")
    
    print_step(6, TOTAL_STEPS, "Running persona clustering...")
    comprehensive_df = combine_segmentations(rfm_df, behavior_df, geo_df)
    
    clusterer = PersonaClusterer(
        n_clusters=CONFIG['clustering']['n_clusters'],
        random_state=CONFIG['clustering']['random_state']
    )
    
    X, feature_cols = clusterer.prepare_features(comprehensive_df)
    X_scaled, scaler = clusterer.scale_features(X)
    labels = clusterer.fit_predict(X_scaled)
    
    persona_names = clusterer.name_clusters(clusterer.model.cluster_centers_, scaler)
    
    comprehensive_df['persona_cluster'] = labels
    comprehensive_df['persona'] = comprehensive_df['persona_cluster'].map(persona_names)
    
    print(f"   Created {CONFIG['clustering']['n_clusters']} persona clusters")
    
    cluster_summary = clusterer.get_cluster_summary(comprehensive_df, labels)
    print("\n   Persona Cluster Summary:")
    print(cluster_summary.to_string(index=True))
    
    print_step(7, TOTAL_STEPS, "Engineering churn features...")
    churn_fe = ChurnFeatureEngineer()
    churn_features = churn_fe.run_full_feature_engineering(
        df, 
        CONFIG['data']['churn_threshold_days']
    )
    print(f"   Created {len(churn_features.columns)} features for {len(churn_features):,} customers")
    
    print_step(8, TOTAL_STEPS, "Training churn prediction model...")
    X_train, X_test, y_train, y_test = churn_fe.prepare_model_inputs(churn_features)
    
    churn_model = ChurnModel(CONFIG['churn_model'])
    churn_model.train(X_train, y_train, feature_names=churn_fe.feature_columns)
    model_metrics = churn_model.evaluate(X_test, y_test)
    
    model_path = Path(CONFIG['export_paths']['models']) / 'churn_model.pkl'
    churn_model.save_model(model_path)
    
    print(f"   Model saved to {model_path}")
    
    importance_df = churn_model.get_feature_importance()
    print("\n   Top 5 Feature Importance:")
    print(importance_df.head().to_string(index=False))
    
    print_step(9, TOTAL_STEPS, "Running survival analysis...")
    survival_analyzer = SurvivalAnalyzer()
    survival_df, kmf, cph = survival_analyzer.run_full_analysis(
        df, 
        CONFIG['data']['churn_threshold_days']
    )
    print("   Survival analysis complete")
    
    survival_summary = survival_analyzer.get_survival_summary()
    print("\n   Survival Summary:")
    for key, value in survival_summary.items():
        print(f"   - {key}: {value}")
    
    print_step(10, TOTAL_STEPS, "Calculating churn risk scores...")
    risk_scorer = RiskScorer()
    
    X_all = churn_features[churn_fe.feature_columns].replace([float('inf'), float('-inf')], 0).fillna(0).values
    churn_features['churn_probability'] = churn_model.predict_proba(X_all)[:, 1]
    
    churn_features = risk_scorer.assign_risk_scores_to_dataframe(churn_features)
    
    at_risk = risk_scorer.prioritize_customers(
        churn_features.merge(rfm_df[['customer_unique_id', 'value_tier']], on='customer_unique_id'),
        value_col='total_spent',
        risk_col='churn_probability'
    )
    print(f"   Identified {len(at_risk):,} at-risk high-value customers")
    
    risk_dist = risk_scorer.get_risk_distribution(churn_features)
    print("\n   Risk Distribution:")
    print(risk_dist.to_string(index=False))
    
    revenue_at_risk = risk_scorer.get_revenue_at_risk(
        churn_features.merge(rfm_df[['customer_unique_id', 'value_tier']], on='customer_unique_id')
    )
    print(f"\n   Revenue at Risk: ${revenue_at_risk['revenue_at_risk']:,.2f}")
    
    print_step(11, TOTAL_STEPS, "Generating product recommendations...")
    mb_analyzer = MarketBasketAnalyzer()
    rules_df, co_occurrence_df = mb_analyzer.run_full_analysis(df, min_support=0.005)
    
    cross_sell = CrossSellAnalyzer()
    affinity_df, co_matrix = cross_sell.run_full_analysis(df)
    
    nba = NextBestAction(comprehensive_df, rules_df)
    recommendations_df = nba.batch_predict_nba(comprehensive_df, segment_col='value_tier')
    
    print(f"   Generated {len(rules_df):,} association rules")
    print(f"   Generated recommendations for {len(recommendations_df):,} customers")
    
    if len(rules_df) > 0:
        print("\n   Top 5 Product Associations:")
        print(rules_df.head().to_string(index=False))
    
    print_header("EXPORTING RESULTS")
    
    print_step(12, TOTAL_STEPS, "Generating visualizations...")
    
    static_dir = Path(CONFIG['export_paths']['static_viz'])
    interactive_dir = Path(CONFIG['export_paths']['interactive_viz'])
    
    try:
        sp.plot_rfm_distribution(rfm_df, static_dir / 'rfm_distribution.png')
        sp.plot_value_tier_distribution(rfm_df, static_dir / 'value_tier_distribution.png')
        sp.plot_persona_clusters_tsne(X_scaled, labels, static_dir / 'persona_clusters_tsne.png')
        sp.plot_churn_risk_distribution(churn_features, static_dir / 'churn_risk_distribution.png')
        sp.plot_feature_importance(importance_df, static_dir / 'feature_importance.png')
        sp.plot_clv_by_segment(comprehensive_df, static_dir / 'clv_by_segment.png')
        sp.plot_revenue_pareto(comprehensive_df, static_dir / 'revenue_pareto.png')
        sp.plot_geographic_distribution(geo_df, static_dir / 'geographic_distribution.png')
        
        try:
            sp.plot_survival_curve(kmf, static_dir / 'survival_curve.png')
        except Exception as e:
            print(f"   Warning: Could not generate survival curve: {e}")
        
        print("   Generated static visualizations")
    except Exception as e:
        print(f"   Warning: Error generating static plots: {e}")
    
    try:
        ip.create_interactive_rfm_scatter(rfm_df, interactive_dir / 'rfm_scatter.html')
        ip.create_interactive_cluster_plot(X_scaled, labels, rfm_df['customer_unique_id'].tolist(), interactive_dir / 'persona_clusters.html')
        ip.create_interactive_risk_dashboard(churn_features, interactive_dir / 'risk_dashboard.html')
        ip.create_interactive_clv_dashboard(comprehensive_df, interactive_dir / 'clv_dashboard.html')
        
        try:
            ip.create_interactive_survival_curve(kmf, interactive_dir / 'survival_curve.html')
        except Exception as e:
            print(f"   Warning: Could not generate interactive survival curve: {e}")
        
        print("   Generated interactive visualizations")
    except Exception as e:
        print(f"   Warning: Error generating interactive plots: {e}")
    
    print_step(13, TOTAL_STEPS, "Exporting CSV files...")
    
    csv_dir = Path(CONFIG['export_paths']['csv'])
    exporter = CSVExporter(anonymizer)
    
    churn_features_with_tier = churn_features.merge(
        rfm_df[['customer_unique_id', 'value_tier']], 
        on='customer_unique_id',
        how='left'
    )
    
    report_gen = ReportGenerator()
    metrics = report_gen.calculate_key_metrics({
        'comprehensive': comprehensive_df,
        'churn': churn_features_with_tier,
        'rfm': rfm_df,
        'model_metrics': model_metrics
    })
    
    exported_files = exporter.export_all({
        'comprehensive': comprehensive_df,
        'churn': churn_features,
        'rfm': rfm_df,
        'recommendations': recommendations_df,
        'metrics': metrics
    }, csv_dir)
    
    print(f"   Exported {len(exported_files)} CSV files")
    
    print_step(14, TOTAL_STEPS, "Generating reports...")
    
    reports_dir = Path(CONFIG['export_paths']['reports'])
    
    report_gen.generate_executive_summary(metrics, reports_dir / 'executive_summary.md')
    report_gen.generate_recommendations_playbook(comprehensive_df, reports_dir / 'recommendations_playbook.md')
    report_gen.generate_technical_documentation(reports_dir / 'technical_documentation.md')
    
    print("   Generated all reports")
    
    print_header("ANALYSIS COMPLETE")
    
    print(f"\nKey Metrics:")
    print(f"  Total Customers Analyzed: {metrics['total_customers']:,}")
    print(f"  Average Customer Value: ${metrics['avg_total_spent']:,.2f}")
    print(f"  Churn Rate: {metrics['churn_rate']:.1%}")
    print(f"  Retention Rate: {metrics['retention_rate']:.1%}")
    print(f"  Revenue at Risk: ${metrics['revenue_at_risk']:,.2f}")
    print(f"  High-Value At-Risk: {metrics['high_value_at_risk']:,}")
    print(f"  Model Accuracy: {metrics['accuracy']:.1%}")
    print(f"  Model ROC-AUC: {metrics['roc_auc']:.3f}")
    
    print(f"\nExported Files:")
    print(f"  CSV: {csv_dir}")
    print(f"  Static Viz: {static_dir}")
    print(f"  Interactive Viz: {interactive_dir}")
    print(f"  Reports: {reports_dir}")
    print(f"  Model: {model_path}")
    
    print("\nPipeline completed successfully!")
    
    return {
        'comprehensive': comprehensive_df,
        'churn': churn_features,
        'rfm': rfm_df,
        'recommendations': recommendations_df,
        'metrics': metrics
    }


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\nERROR: Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
