import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


def save_html(fig, filepath: str) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(filepath), include_plotlyjs='cdn')
    print(f"Saved: {filepath}")


def create_interactive_rfm_scatter(rfm_df: pd.DataFrame, save_path: str = None) -> go.Figure:
    fig = px.scatter_3d(
        rfm_df,
        x='recency',
        y='frequency',
        z='monetary',
        color='value_tier',
        title='Interactive RFM Analysis',
        labels={
            'recency': 'Recency (Days)',
            'frequency': 'Frequency (Orders)',
            'monetary': 'Monetary Value ($)',
            'value_tier': 'Value Tier'
        },
        category_orders={'value_tier': ['Bronze', 'Silver', 'Gold', 'Platinum']},
        color_discrete_map={
            'Platinum': '#FFD700',
            'Gold': '#FFA500',
            'Silver': '#C0C0C0',
            'Bronze': '#CD7F32'
        },
        hover_data=['customer_unique_id', 'rfm_total'],
        opacity=0.7
    )
    
    fig.update_layout(
        scene=dict(
            xaxis_title='Recency (Days)',
            yaxis_title='Frequency (Orders)',
            zaxis_title='Monetary ($)'
        ),
        width=1000,
        height=700
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_cluster_plot(
    X: np.ndarray, 
    labels: np.ndarray,
    customer_ids: list = None,
    save_path: str = None
) -> go.Figure:
    from sklearn.manifold import TSNE
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)
    
    df = pd.DataFrame({
        'x': X_tsne[:, 0],
        'y': X_tsne[:, 1],
        'cluster': labels.astype(str)
    })
    
    if customer_ids is not None:
        df['customer_id'] = customer_ids
    
    fig = px.scatter(
        df,
        x='x',
        y='y',
        color='cluster',
        title='Customer Persona Clusters (Interactive t-SNE)',
        labels={'x': 't-SNE Dimension 1', 'y': 't-SNE Dimension 2', 'cluster': 'Persona Cluster'},
        hover_data=['customer_id'] if customer_ids else None,
        opacity=0.7
    )
    
    fig.update_layout(width=1000, height=700)
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_geographic_map(geo_df: pd.DataFrame, save_path: str = None) -> go.Figure:
    state_data = geo_df.groupby('customer_state').agg({
        'customer_unique_id': 'count',
        'total_spent': 'sum' if 'total_spent' in geo_df.columns else 'count'
    }).reset_index()
    
    state_data.columns = ['state', 'customer_count', 'total_revenue']
    
    fig = px.choropleth(
        state_data,
        locations='state',
        locationmode='ISO-3',
        color='customer_count',
        hover_name='state',
        hover_data=['total_revenue', 'customer_count'],
        title='Geographic Distribution of Customers',
        color_continuous_scale=px.colors.sequential.Blues
    )
    
    fig.update_layout(width=1000, height=600)
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_survival_curve(kmf, save_path: str = None) -> go.Figure:
    survival_df = pd.DataFrame({
        'timeline': kmf.timeline,
        'survival_probability': kmf.survival_function_.values.flatten()
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=survival_df['timeline'],
        y=survival_df['survival_probability'],
        mode='lines',
        name='Survival Probability',
        line=dict(color='steelblue', width=3),
        fill='tozeroy',
        fillcolor='rgba(70, 130, 180, 0.3)'
    ))
    
    median = kmf.median_survival_time_
    if not np.isinf(median):
        fig.add_vline(
            x=median, 
            line_dash='dash', 
            line_color='red',
            annotation_text=f'Median: {median:.0f} days',
            annotation_position='top'
        )
    
    fig.update_layout(
        title='Interactive Customer Survival Curve',
        xaxis_title='Days',
        yaxis_title='Survival Probability',
        width=1000,
        height=600,
        hovermode='x unified'
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_cohort_heatmap(retention_matrix: pd.DataFrame, save_path: str = None) -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=retention_matrix.values,
        x=[str(i) for i in retention_matrix.columns],
        y=[str(idx) for idx in retention_matrix.index],
        colorscale='YlGnBu',
        colorbar=dict(title='Retention Rate (%)'),
        hoverongaps=False
    ))
    
    fig.update_layout(
        title='Interactive Cohort Retention Heatmap',
        xaxis_title='Months Since First Purchase',
        yaxis_title='Cohort (First Purchase Month)',
        width=1200,
        height=800
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_risk_dashboard(risk_df: pd.DataFrame, save_path: str = None) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Churn Probability Distribution', 'Risk Level Distribution'),
        specs=[[{'type': 'histogram'}, {'type': 'bar'}]]
    )
    
    if 'churn_probability' in risk_df.columns:
        fig.add_trace(
            go.Histogram(
                x=risk_df['churn_probability'],
                nbinsx=30,
                name='Churn Probability',
                marker_color='crimson',
                opacity=0.7
            ),
            row=1, col=1
        )
    
    if 'risk_level' in risk_df.columns:
        risk_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        risk_counts = risk_df['risk_level'].value_counts().reindex(risk_order)
        
        colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#c0392b']
        
        fig.add_trace(
            go.Bar(
                x=risk_counts.index,
                y=risk_counts.values,
                name='Risk Distribution',
                marker_color=colors
            ),
            row=1, col=2
        )
    
    fig.update_layout(
        title_text='Interactive Churn Risk Dashboard',
        width=1200,
        height=500,
        showlegend=False
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_clv_dashboard(comprehensive_df: pd.DataFrame, save_path: str = None) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('CLV Distribution by Value Tier', 'Revenue by Persona'),
        specs=[[{'type': 'box'}, {'type': 'bar'}]]
    )
    
    if 'value_tier' in comprehensive_df.columns and 'monetary' in comprehensive_df.columns:
        tier_order = ['Bronze', 'Silver', 'Gold', 'Platinum']
        colors = ['#CD7F32', '#C0C0C0', '#FFA500', '#FFD700']
        
        for i, tier in enumerate(tier_order):
            tier_data = comprehensive_df[comprehensive_df['value_tier'] == tier]['monetary']
            fig.add_trace(
                go.Box(
                    y=tier_data,
                    name=tier,
                    marker_color=colors[i]
                ),
                row=1, col=1
            )
    
    if 'persona' in comprehensive_df.columns and 'monetary' in comprehensive_df.columns:
        persona_revenue = comprehensive_df.groupby('persona')['monetary'].sum().sort_values(ascending=True)
        
        fig.add_trace(
            go.Bar(
                x=persona_revenue.values,
                y=persona_revenue.index,
                orientation='h',
                name='Revenue',
                marker_color='steelblue'
            ),
            row=1, col=2
        )
    
    fig.update_layout(
        title_text='Interactive Customer Lifetime Value Dashboard',
        width=1400,
        height=600,
        showlegend=False
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_revenue_trends(monthly_stats: pd.DataFrame, save_path: str = None) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Monthly Revenue Trends', 'Monthly Repeat Customer Rate'),
        vertical_spacing=0.15
    )
    
    if 'total_revenue' in monthly_stats.columns:
        fig.add_trace(
            go.Scatter(
                x=monthly_stats.index,
                y=monthly_stats['total_revenue'],
                mode='lines+markers',
                name='Revenue',
                line=dict(color='steelblue', width=2),
                fill='tozeroy',
                fillcolor='rgba(70, 130, 180, 0.3)'
            ),
            row=1, col=1
        )
    
    if 'repeat_rate' in monthly_stats.columns:
        fig.add_trace(
            go.Scatter(
                x=monthly_stats.index,
                y=monthly_stats['repeat_rate'],
                mode='lines+markers',
                name='Repeat Rate',
                line=dict(color='forestgreen', width=2)
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title_text='Interactive Revenue & Retention Trends',
        width=1200,
        height=800,
        showlegend=True,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text='Month', row=2, col=1)
    fig.update_yaxes(title_text='Revenue ($)', row=1, col=1)
    fig.update_yaxes(title_text='Repeat Rate (%)', row=2, col=1)
    
    if save_path:
        save_html(fig, save_path)
    
    return fig


def create_interactive_journey_flow(geo_df: pd.DataFrame, save_path: str = None) -> go.Figure:
    if 'journey_stage' in geo_df.columns:
        stage_counts = geo_df['journey_stage'].value_counts()
        
        fig = px.bar(
            stage_counts,
            x=stage_counts.index,
            y=stage_counts.values,
            title='Customer Journey Stage Distribution',
            labels={'index': 'Journey Stage', 'y': 'Customer Count'},
            color=stage_counts.values,
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(width=1000, height=600)
        
        if save_path:
            save_html(fig, save_path)
        
        return fig
    
    return go.Figure()


def create_executive_dashboard(all_data: dict, save_path: str = None) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            'Value Tier Distribution',
            'Churn Risk Distribution',
            'Revenue by Segment',
            'Top 10 States',
            'Journey Stage Distribution',
            'Monthly Trend'
        ),
        specs=[
            [{'type': 'pie'}, {'type': 'pie'}, {'type': 'bar'}],
            [{'type': 'bar'}, {'type': 'bar'}, {'type': 'scatter'}]
        ]
    )
    
    if 'rfm' in all_data:
        tier_counts = all_data['rfm']['value_tier'].value_counts()
        fig.add_trace(
            go.Pie(labels=tier_counts.index, values=tier_counts.values, name='Tiers'),
            row=1, col=1
        )
    
    if 'churn' in all_data and 'risk_level' in all_data['churn'].columns:
        risk_counts = all_data['churn']['risk_level'].value_counts()
        fig.add_trace(
            go.Pie(labels=risk_counts.index, values=risk_counts.values, name='Risk'),
            row=1, col=2
        )
    
    fig.update_layout(
        title_text='Executive Dashboard - Customer Analytics',
        width=1500,
        height=900,
        showlegend=False
    )
    
    if save_path:
        save_html(fig, save_path)
    
    return fig
