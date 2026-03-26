import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def save_figure(fig, filepath: str, dpi: int = 300) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {filepath}")


def plot_rfm_distribution(rfm_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].hist(rfm_df['recency'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Recency (Days)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Recency Distribution')
    
    axes[1].hist(rfm_df['frequency'], bins=30, color='darkorange', edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Frequency (Orders)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Frequency Distribution')
    
    axes[2].hist(rfm_df['monetary'], bins=30, color='forestgreen', edgecolor='black', alpha=0.7)
    axes[2].set_xlabel('Monetary (Total Spent)')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Monetary Distribution')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_rfm_3d_scatter(rfm_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    tier_colors = {
        'Platinum': '#FFD700',
        'Gold': '#FFA500',
        'Silver': '#C0C0C0',
        'Bronze': '#CD7F32'
    }
    
    for tier in ['Bronze', 'Silver', 'Gold', 'Platinum']:
        mask = rfm_df['value_tier'] == tier
        ax.scatter(
            rfm_df.loc[mask, 'recency'],
            rfm_df.loc[mask, 'frequency'],
            rfm_df.loc[mask, 'monetary'],
            c=tier_colors.get(tier, 'gray'),
            label=tier,
            alpha=0.6,
            s=20
        )
    
    ax.set_xlabel('Recency (Days)')
    ax.set_ylabel('Frequency (Orders)')
    ax.set_zlabel('Monetary ($)')
    ax.set_title('RFM 3D Distribution by Value Tier')
    ax.legend()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_value_tier_distribution(rfm_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    tier_counts = rfm_df['value_tier'].value_counts()
    tier_order = ['Bronze', 'Silver', 'Gold', 'Platinum']
    tier_counts = tier_counts.reindex(tier_order)
    
    colors = ['#CD7F32', '#C0C0C0', '#FFA500', '#FFD700']
    
    axes[0].pie(tier_counts, labels=tier_counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0].set_title('Customer Distribution by Value Tier')
    
    tier_revenue = rfm_df.groupby('value_tier')['monetary'].sum().reindex(tier_order)
    bars = axes[1].bar(tier_revenue.index, tier_revenue.values, color=colors, edgecolor='black')
    axes[1].set_xlabel('Value Tier')
    axes[1].set_ylabel('Total Revenue ($)')
    axes[1].set_title('Revenue by Value Tier')
    
    for bar, val in zip(bars, tier_revenue.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'${val/1e6:.1f}M', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_persona_clusters_tsne(
    X: np.ndarray, 
    labels: np.ndarray, 
    save_path: str = None
) -> plt.Figure:
    from sklearn.manifold import TSNE
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    scatter = ax.scatter(
        X_tsne[:, 0], 
        X_tsne[:, 1], 
        c=labels, 
        cmap='tab10', 
        alpha=0.6, 
        s=20
    )
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('Customer Persona Clusters (t-SNE Visualization)')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Cluster')
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_churn_risk_distribution(risk_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    if 'churn_probability' in risk_df.columns:
        axes[0].hist(risk_df['churn_probability'], bins=30, color='crimson', edgecolor='black', alpha=0.7)
        axes[0].axvline(x=0.5, color='red', linestyle='--', label='Threshold')
        axes[0].set_xlabel('Churn Probability')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Churn Probability Distribution')
        axes[0].legend()
    
    if 'risk_level' in risk_df.columns:
        risk_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        risk_counts = risk_df['risk_level'].value_counts().reindex(risk_order)
        
        colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#c0392b']
        axes[1].bar(risk_counts.index, risk_counts.values, color=colors, edgecolor='black')
        axes[1].set_xlabel('Risk Level')
        axes[1].set_ylabel('Customer Count')
        axes[1].set_title('Customer Distribution by Risk Level')
        
        for i, (idx, val) in enumerate(zip(risk_counts.index, risk_counts.values)):
            axes[1].text(i, val, f'{val:,}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_survival_curve(kmf, save_path: str = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    kmf.plot_survival_function(ax=ax)
    
    ax.set_xlabel('Days')
    ax.set_ylabel('Survival Probability')
    ax.set_title('Customer Survival Curve (Kaplan-Meier)')
    ax.grid(True, alpha=0.3)
    
    median = kmf.median_survival_time_
    if not np.isinf(median):
        ax.axvline(x=median, color='red', linestyle='--', label=f'Median: {median:.0f} days')
        ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    
    importance_df = importance_df.sort_values('importance', ascending=True)
    
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(importance_df)))
    
    bars = ax.barh(importance_df['feature'], importance_df['importance'], color=colors)
    
    ax.set_xlabel('Importance')
    ax.set_ylabel('Feature')
    ax.set_title('Churn Prediction - Feature Importance')
    
    for bar, val in zip(bars, importance_df['importance']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
               f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_cohort_heatmap(retention_matrix: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 10))
    
    sns.heatmap(
        retention_matrix, 
        annot=True, 
        fmt='.0f', 
        cmap='YlGnBu',
        ax=ax,
        cbar_kws={'label': 'Retention Rate (%)'}
    )
    
    ax.set_xlabel('Months Since First Purchase')
    ax.set_ylabel('Cohort (First Purchase Month)')
    ax.set_title('Customer Cohort Retention Heatmap')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_clv_by_segment(comprehensive_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    if 'value_tier' in comprehensive_df.columns and 'monetary' in comprehensive_df.columns:
        tier_order = ['Bronze', 'Silver', 'Gold', 'Platinum']
        comprehensive_df.boxplot(
            column='monetary', 
            by='value_tier', 
            ax=axes[0],
            positions=range(len(tier_order))
        )
        axes[0].set_xticklabels(tier_order)
        axes[0].set_xlabel('Value Tier')
        axes[0].set_ylabel('Total Spent ($)')
        axes[0].set_title('Customer Value Distribution by Tier')
        fig.suptitle('')
    
    if 'persona' in comprehensive_df.columns and 'monetary' in comprehensive_df.columns:
        persona_spending = comprehensive_df.groupby('persona')['monetary'].mean().sort_values(ascending=True)
        
        axes[1].barh(persona_spending.index, persona_spending.values, color='steelblue')
        axes[1].set_xlabel('Average Total Spent ($)')
        axes[1].set_ylabel('Persona')
        axes[1].set_title('Average Customer Value by Persona')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_revenue_pareto(comprehensive_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sorted_df = comprehensive_df.sort_values('monetary', ascending=False).reset_index(drop=True)
    sorted_df['cumulative_pct'] = sorted_df['monetary'].cumsum() / sorted_df['monetary'].sum() * 100
    sorted_df['customer_pct'] = (sorted_df.index + 1) / len(sorted_df) * 100
    
    ax.fill_between(sorted_df['customer_pct'], sorted_df['cumulative_pct'], alpha=0.3, color='steelblue')
    ax.plot(sorted_df['customer_pct'], sorted_df['cumulative_pct'], color='steelblue', linewidth=2)
    
    ax.axhline(y=80, color='red', linestyle='--', label='80% Revenue Line')
    ax.axhline(y=20, color='orange', linestyle='--', label='20% Revenue Line')
    
    ax.set_xlabel('Cumulative % of Customers')
    ax.set_ylabel('Cumulative % of Revenue')
    ax.set_title('Pareto Analysis: Customer Revenue Contribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_monthly_revenue_trends(monthly_stats: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    if 'total_revenue' in monthly_stats.columns:
        axes[0].plot(monthly_stats.index, monthly_stats['total_revenue'], 
                    marker='o', linewidth=2, color='steelblue')
        axes[0].fill_between(monthly_stats.index, monthly_stats['total_revenue'], alpha=0.3)
        axes[0].set_xlabel('Month')
        axes[0].set_ylabel('Total Revenue ($)')
        axes[0].set_title('Monthly Revenue Trends')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3)
    
    if 'repeat_rate' in monthly_stats.columns:
        axes[1].plot(monthly_stats.index, monthly_stats['repeat_rate'], 
                    marker='s', linewidth=2, color='forestgreen', label='Repeat Rate')
        axes[1].set_xlabel('Month')
        axes[1].set_ylabel('Repeat Rate (%)')
        axes[1].set_title('Monthly Repeat Customer Rate')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_geographic_distribution(geo_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    state_counts = geo_df['customer_state'].value_counts().head(15)
    
    axes[0].barh(state_counts.index[::-1], state_counts.values[::-1], color='steelblue')
    axes[0].set_xlabel('Number of Customers')
    axes[0].set_ylabel('State')
    axes[0].set_title('Top 15 States by Customer Count')
    
    if 'total_spent' in geo_df.columns:
        state_revenue = geo_df.groupby('customer_state')['total_spent'].sum().sort_values(ascending=True).tail(15)
        
        axes[1].barh(state_revenue.index, state_revenue.values, color='darkorange')
        axes[1].set_xlabel('Total Revenue ($)')
        axes[1].set_ylabel('State')
        axes[1].set_title('Top 15 States by Revenue')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig
