import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from streamlit.components.v1 import html as st_html
import pickle

st.set_page_config(
    page_title="Customer Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
EXPORTS_DIR = BASE_DIR / "exports"
CSV_DIR = EXPORTS_DIR / "csv"
STATIC_VIZ_DIR = EXPORTS_DIR / "visualizations" / "static"
INTERACTIVE_VIZ_DIR = EXPORTS_DIR / "visualizations" / "interactive"
REPORTS_DIR = EXPORTS_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        font-size: 1rem;
    }
    div[data-testid="stSidebarNav"] {display: none;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_csv_data():
    data = {}
    csv_files = {
        'segments': 'customer_segments_final.csv',
        'churn_predictions': 'churn_predictions.csv',
        'at_risk_customers': 'at_risk_customers_priority.csv',
        'recommendations': 'product_recommendations.csv',
        'metrics': 'executive_metrics.csv'
    }
    
    for key, filename in csv_files.items():
        filepath = CSV_DIR / filename
        if filepath.exists():
            try:
                data[key] = pd.read_csv(filepath)
            except Exception as e:
                st.warning(f"Could not load {filename}: {e}")
    
    return data

@st.cache_data
def load_model():
    model_path = MODELS_DIR / "churn_model.pkl"
    if model_path.exists():
        try:
            with open(model_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

@st.cache_data
def load_report(filename):
    filepath = REPORTS_DIR / filename
    if filepath.exists():
        try:
            with open(filepath, 'r') as f:
                return f.read()
        except Exception:
            return None
    return None

@st.cache_data
def load_html_viz(filename):
    filepath = INTERACTIVE_VIZ_DIR / filename
    if filepath.exists():
        try:
            with open(filepath, 'r') as f:
                return f.read()
        except Exception:
            return None
    return None

def display_metric_card(label, value, delta=None, format_str=None):
    if format_str and isinstance(value, (int, float)):
        if format_str == 'currency':
            formatted_value = f"${value:,.2f}"
        elif format_str == 'percent':
            formatted_value = f"{value:.1%}"
        elif format_str == 'number':
            formatted_value = f"{value:,}"
        else:
            formatted_value = str(value)
    else:
        formatted_value = str(value)
    
    st.metric(label=label, value=formatted_value, delta=delta)

def main():
    st.markdown('<p class="main-header">Customer Segmentation & Retention Analytics</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    data = load_csv_data()
    model_data = load_model()
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Executive Summary",
        "Customer Segments", 
        "Churn Analysis",
        "At-Risk Customers",
        "Visualizations",
        "Reports"
    ])
    
    with tab1:
        st.header("Key Performance Indicators")
        
        if 'metrics' in data and len(data['metrics']) > 0:
            metrics = data['metrics'].iloc[0].to_dict()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                display_metric_card("Total Customers", metrics.get('total_customers', 0), format_str='number')
                display_metric_card("Total Revenue", metrics.get('total_revenue', 0), format_str='currency')
            
            with col2:
                display_metric_card("Avg Customer Value", metrics.get('avg_total_spent', 0), format_str='currency')
                display_metric_card("Median Customer Value", metrics.get('median_total_spent', 0), format_str='currency')
            
            with col3:
                display_metric_card("Churn Rate", metrics.get('churn_rate', 0), format_str='percent')
                display_metric_card("Retention Rate", metrics.get('retention_rate', 0), format_str='percent')
            
            with col4:
                display_metric_card("Revenue at Risk", metrics.get('revenue_at_risk', 0), format_str='currency')
                display_metric_card("High-Value At-Risk", metrics.get('high_value_at_risk', 0), format_str='number')
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Segment Distribution")
                if all(k in metrics for k in ['platinum_customers', 'gold_customers', 'silver_customers', 'bronze_customers']):
                    segment_data = {
                        'Tier': ['Platinum', 'Gold', 'Silver', 'Bronze'],
                        'Customers': [
                            metrics.get('platinum_customers', 0),
                            metrics.get('gold_customers', 0),
                            metrics.get('silver_customers', 0),
                            metrics.get('bronze_customers', 0)
                        ]
                    }
                    fig = px.pie(segment_data, values='Customers', names='Tier', 
                               title='Customer Distribution by Value Tier',
                               color='Tier',
                               color_discrete_map={
                                   'Platinum': '#FFD700',
                                   'Gold': '#FFA500',
                                   'Silver': '#C0C0C0',
                                   'Bronze': '#CD7F32'
                               })
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Model Performance")
                if model_data:
                    st.info(f"""
                    **Churn Prediction Model**
                    
                    - **Accuracy:** {metrics.get('accuracy', 0):.1%}
                    - **ROC-AUC Score:** {metrics.get('roc_auc', 0):.3f}
                    - **Precision:** {metrics.get('precision', 0):.1%}
                    - **Recall:** {metrics.get('recall', 0):.1%}
                    - **F1 Score:** {metrics.get('f1', 0):.1%}
                    """)
                else:
                    st.warning("Model not loaded. Run analysis first.")
        
        else:
            st.warning("No metrics data found. Please run the analysis first using `python run_analysis.py`")
    
    with tab2:
        st.header("Customer Segmentation")
        
        if 'segments' in data:
            segments_df = data['segments']
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("Segment Overview")
                
                if 'value_tier' in segments_df.columns:
                    tier_counts = segments_df['value_tier'].value_counts()
                    st.dataframe(tier_counts.reset_index().rename(columns={'index': 'Tier', 'value_tier': 'Count'}), 
                               use_container_width=True)
                
                if 'persona' in segments_df.columns:
                    st.subheader("Persona Distribution")
                    persona_counts = segments_df['persona'].value_counts()
                    st.dataframe(persona_counts.reset_index().rename(columns={'index': 'Persona', 'persona': 'Count'}),
                               use_container_width=True)
            
            with col2:
                st.subheader("Segment Data")
                
                display_cols = ['customer_unique_id', 'value_tier', 'persona', 'r_score', 'f_score', 'm_score']
                available_cols = [col for col in display_cols if col in segments_df.columns]
                
                st.dataframe(segments_df[available_cols].head(100), use_container_width=True)
                
                st.download_button(
                    label="Download Full Segments CSV",
                    data=segments_df.to_csv(index=False),
                    file_name="customer_segments.csv",
                    mime="text/csv"
                )
        else:
            st.warning("No segments data found. Please run the analysis first.")
    
    with tab3:
        st.header("Churn Analysis")
        
        if 'churn_predictions' in data:
            churn_df = data['churn_predictions']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Risk Distribution")
                
                if 'risk_level' in churn_df.columns:
                    risk_counts = churn_df['risk_level'].value_counts()
                    risk_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
                    risk_counts = risk_counts.reindex([r for r in risk_order if r in risk_counts.index])
                    
                    fig = px.bar(
                        x=risk_counts.index,
                        y=risk_counts.values,
                        title='Customer Distribution by Risk Level',
                        labels={'x': 'Risk Level', 'y': 'Customer Count'},
                        color=risk_counts.index,
                        color_discrete_map={
                            'Very Low': '#2ecc71',
                            'Low': '#f1c40f',
                            'Medium': '#e67e22',
                            'High': '#e74c3c',
                            'Very High': '#c0392b'
                        }
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Churn Probability Distribution")
                
                if 'churn_probability' in churn_df.columns:
                    fig = px.histogram(
                        churn_df,
                        x='churn_probability',
                        nbins=30,
                        title='Churn Probability Distribution',
                        labels={'churn_probability': 'Churn Probability', 'count': 'Frequency'}
                    )
                    fig.add_vline(x=0.5, line_dash="dash", line_color="red", 
                                annotation_text="Threshold")
                    st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Churn Predictions Data")
            
            display_cols = ['customer_unique_id', 'churn_probability', 'risk_level', 
                          'days_since_last', 'total_spent', 'order_count']
            available_cols = [col for col in display_cols if col in churn_df.columns]
            
            st.dataframe(churn_df[available_cols].head(100), use_container_width=True)
            
            if 'risk_level' in churn_df.columns:
                risk_filter = st.selectbox(
                    "Filter by Risk Level",
                    ['All'] + list(churn_df['risk_level'].unique())
                )
                
                if risk_filter != 'All':
                    filtered_df = churn_df[churn_df['risk_level'] == risk_filter]
                    st.dataframe(filtered_df[available_cols], use_container_width=True)
        
        else:
            st.warning("No churn predictions data found. Please run the analysis first.")
    
    with tab4:
        st.header("At-Risk High-Value Customers")
        
        if 'at_risk_customers' in data:
            at_risk_df = data['at_risk_customers']
            
            st.markdown("""
            **High-value customers at risk of churning who require immediate attention.**
            
            These customers have been identified as having high churn probability AND high customer value.
            """)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total At-Risk", len(at_risk_df))
            
            with col2:
                if 'monetary' in at_risk_df.columns:
                    st.metric("Revenue at Risk", f"${at_risk_df['monetary'].sum():,.2f}")
                elif 'total_spent' in at_risk_df.columns:
                    st.metric("Revenue at Risk", f"${at_risk_df['total_spent'].sum():,.2f}")
            
            with col3:
                if 'churn_probability' in at_risk_df.columns:
                    st.metric("Avg Churn Prob", f"{at_risk_df['churn_probability'].mean():.1%}")
            
            st.markdown("---")
            
            st.subheader("Priority Customer List")
            
            display_cols = ['customer_unique_id', 'value_tier', 'churn_probability', 
                          'risk_level', 'days_since_last', 'recommended_action']
            available_cols = [col for col in display_cols if col in at_risk_df.columns]
            
            st.dataframe(
                at_risk_df[available_cols].head(50),
                use_container_width=True,
                height=400
            )
            
            st.download_button(
                label="Download At-Risk Customers CSV",
                data=at_risk_df.to_csv(index=False),
                file_name="at_risk_customers.csv",
                mime="text/csv"
            )
        
        else:
            st.warning("No at-risk customer data found. Please run the analysis first.")
    
    with tab5:
        st.header("Visualizations")
        
        viz_tabs = st.tabs(["Static Charts", "Interactive Dashboards"])
        
        with viz_tabs[0]:
            st.subheader("Static Visualizations (PNG)")
            
            static_files = list(STATIC_VIZ_DIR.glob("*.png")) if STATIC_VIZ_DIR.exists() else []
            
            if static_files:
                cols_per_row = 2
                for i in range(0, len(static_files), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(static_files):
                            img_path = static_files[i + j]
                            col.image(str(img_path), caption=img_path.stem.replace('_', ' ').title(), use_container_width=True)
            else:
                st.warning("No static visualizations found. Please run the analysis first.")
        
        with viz_tabs[1]:
            st.subheader("Interactive Dashboards (HTML)")
            
            interactive_files = list(INTERACTIVE_VIZ_DIR.glob("*.html")) if INTERACTIVE_VIZ_DIR.exists() else []
            
            if interactive_files:
                for html_file in interactive_files:
                    with st.expander(html_file.stem.replace('_', ' ').title(), expanded=False):
                        html_content = load_html_viz(html_file.name)
                        if html_content:
                            st_html(html_content, height=600, scrolling=True)
            else:
                st.warning("No interactive visualizations found. Please run the analysis first.")
    
    with tab6:
        st.header("Reports")
        
        report_files = {
            'Executive Summary': 'executive_summary.md',
            'Recommendations Playbook': 'recommendations_playbook.md',
            'Technical Documentation': 'technical_documentation.md'
        }
        
        report_tabs = st.tabs(list(report_files.keys()))
        
        for tab, (report_name, filename) in zip(report_tabs, report_files.items()):
            with tab:
                report_content = load_report(filename)
                
                if report_content:
                    st.markdown(report_content)
                    
                    st.download_button(
                        label=f"Download {report_name}",
                        data=report_content,
                        file_name=filename,
                        mime="text/markdown"
                    )
                else:
                    st.warning(f"Report '{filename}' not found. Please run the analysis first.")

def sidebar():
    with st.sidebar:
        st.title("Customer Analytics")
        st.markdown("---")
        
        st.markdown("""
        ### Navigation
        
        - **Executive Summary**: KPIs and key metrics
        - **Customer Segments**: RFM and persona data
        - **Churn Analysis**: Risk distribution and predictions
        - **At-Risk Customers**: Priority intervention list
        - **Visualizations**: Charts and dashboards
        - **Reports**: Detailed analysis reports
        
        ---
        
        ### Quick Actions
        """)
        
        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.markdown("---")
        
        st.markdown("""
        ### Data Status
        """)
        
        data = load_csv_data()
        
        status_items = [
            ("Segments", "segments"),
            ("Churn Predictions", "churn_predictions"),
            ("At-Risk Customers", "at_risk_customers"),
            ("Recommendations", "recommendations"),
            ("Metrics", "metrics")
        ]
        
        for name, key in status_items:
            status = "✅" if key in data and len(data[key]) > 0 else "❌"
            st.markdown(f"{status} {name}")
        
        st.markdown("---")
        
        model_data = load_model()
        model_status = "✅ Loaded" if model_data else "❌ Not Found"
        st.markdown(f"**Model:** {model_status}")
        
        st.markdown("---")
        
        st.markdown("""
        ### About
        
        This dashboard displays results from the Customer Segmentation & Retention Analysis pipeline.
        
        **To generate data:**
        ```bash
        python run_analysis.py
        ```
        
        ---
        
        *Built with Streamlit*
        """)

if __name__ == "__main__":
    sidebar()
    main()
