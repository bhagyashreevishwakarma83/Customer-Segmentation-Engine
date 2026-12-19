import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Premium Page Config & Theme Initialization
st.set_page_config(
    page_title="Chic Analytics Dashboard", 
    page_icon="👑", 
    layout="wide" # Switches to wide mode for a spacious, modern look
)

# 2. Luxury Custom CSS Styling Block
st.markdown("""
    <style>
    /* Global Page Styling */
    .stApp {
        background: linear-gradient(135deg, #FFF5F7 0%, #FFEBEF 100%);
    }
    
    /* Elegant Font & Typography Overrides - Forced High Contrast */
    h1, h2, h3, p, span, label, li, .stTabs button {
        color: #5C0632 !important; /* Rich Deep Plum */
        font-family: 'Poppins', 'Segoe UI', sans-serif;
    }
    
    /* Ensuring all standard markdown body text and bullet points are explicitly dark and visible */
    .stMarkdown p, .stMarkdown li {
        color: #4A0225 !important;
        font-weight: 500 !important;
    }
    
    h1 {
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    /* Sidebar Makeover */
    [data-testid="stSidebar"] {
        background-color: #FFF0F3 !important;
        border-right: 2px solid #FFD1DC;
    }
    
    /* Premium KPI Metric Cards Layout */
    .kpi-container {
        display: flex;
        gap: 20px;
        margin-bottom: 25px;
    }
    
    .kpi-card {
        background-color: #FFFFFF;
        padding: 22px;
        border-radius: 16px;
        flex: 1;
        text-align: center;
        border: 1px solid #FFE4E8;
        box-shadow: 0px 10px 25px rgba(255, 182, 193, 0.2);
        transition: transform 0.3s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-5px);
        border-color: #FF69B4;
    }
    
    .kpi-val {
        font-size: 28px;
        font-weight: bold;
        color: #FF1493 !important;
        margin-bottom: 5px;
    }
    
    .kpi-label {
        font-size: 13px;
        color: #8C5374 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    /* Beautiful Tab Navigation Design */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #FFE4E8;
        padding: 10px 25px;
        border-radius: 20px;
        font-weight: 600;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.02);
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #FF69B4 !important;
        border-color: #FF69B4;
    }

    .stTabs [aria-selected="true"] {
        background-color: #FF69B4 !important;
        color: #FFFFFF !important;
        border-color: #FF69B4 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Cache and Load Data Pipeline
@st.cache_data
def load_data():
    df = pd.read_csv('Mall_Customers.csv')
    return df.drop(columns=['CustomerID'])

df = load_data()

# 4. Interactive Sidebar Hyperparameter Tuning
st.sidebar.markdown("# 🎀 App Controls")
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Adjust Hyperparameters")

num_clusters = st.sidebar.slider(
    "Number of Clusters (K)", 
    min_value=2, 
    max_value=10, 
    value=5
)

st.sidebar.markdown("<br><br>---", unsafe_allow_html=True)
st.sidebar.markdown("✨ *Built by Bhagyashree Vishwakarma*")

# 5. Core Machine Learning Pipeline Engine
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=num_clusters, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# 6. Header Title Section (Simplified & Styled)
# CHANGE: "Engine" renamed to "Dashboard"
st.title("🏷️ Customer Segmentation Dashboard")
st.markdown("<p style='font-size:16px; margin-top:-10px; color:#5C0632; font-weight: 600;'>Transforming complex customer behaviors into elegant marketing segments using Unsupervised AI.</p>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# 7. Modern Multi-Tab Design Layout
tab1, tab2, tab3 = st.tabs(["💅 Interactive Dashboard", "📊 Explore Raw Data", "✨ Strategy & Insights"])

with tab1:
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Live KPI Metric Highlights via Custom styled HTML columns
    st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-val">{len(df)}</div>
                <div class="kpi-label">Total Shoppers Tracked</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">{num_clusters}</div>
                <div class="kpi-label">Active Segments (K)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">${int(df['Annual Income (k$)'].mean())}k</div>
                <div class="kpi-label">Average Income</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">{int(df['Spending Score (1-100)'].mean())}/100</div>
                <div class="kpi-label">Avg Spending Index</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Side-by-side layouts using modern structural columns
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("### 🗺️ Live Behavioral Space Cluster Mapping")
        
        girlie_palette = ["#FF69B4", "#BA55D3", "#FF7F50", "#FF1493", "#9370DB", 
                          "#FFB6C1", "#DDA0DD", "#FA8072", "#C71585", "#E6E6FA"]
        selected_colors = girlie_palette[:num_clusters]

        fig, ax = plt.subplots(figsize=(10, 5.7))
        fig.patch.set_facecolor('#FFF5F7') # Matches soft canvas backdrop
        ax.set_facecolor('#FFFFFF')

        sns.scatterplot(
            x='Annual Income (k$)', 
            y='Spending Score (1-100)', 
            hue='Cluster', 
            data=df, 
            palette=selected_colors, 
            s=140, 
            alpha=0.9,
            ax=ax,
            edgecolor='#5C0632',
            linewidth=0.6
        )

        # CHANGE: title says what the chart really shows
        ax.set_title('Customer Clusters', fontsize=12, weight='bold', color='#5C0632')
        ax.set_xlabel('Annual Income (k$)', fontsize=10, weight='bold', color='#5C0632')
        ax.set_ylabel('Spending Score (1-100)', fontsize=10, weight='bold', color='#5C0632')
        ax.grid(True, linestyle=':', alpha=0.5, color='#FFB6C1')
        ax.legend(title='👑 Cluster ID', facecolor='#FFFFFF', edgecolor='#FFB6C1')
        
        st.pyplot(fig)
        plt.close(fig)  # CHANGE: frees memory when the slider is moved

    with col2:
        st.markdown("### 📊 Segment Demographic Profiles")
        profile_table = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
        
        # Display an beautifully color-mapped mathematical matrix profile 
        st.dataframe(
            profile_table.style.format("{:.1f}").background_gradient(cmap='RdPu'),
            use_container_width=True,
            height=280
        )
        
        st.markdown("""
        💡 **How to interpret:** Move the slider in the sidebar! 
        Watch how the metrics, cluster maps, and demographic matrices adjust synchronously as the model finds new sub-populations.
        """)

with tab2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔍 Filter and Search Raw Consumer Database")
    
    # CHANGE: dropdown instead of text box (typing "male" also matched "female")
    gender = st.selectbox("Filter by gender:", ["All", "Male", "Female"])
    
    filtered_df = df.copy()
    if gender != "All":
        filtered_df = filtered_df[filtered_df["Genre"] == gender]
        
    st.dataframe(filtered_df, use_container_width=True)

with tab3:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🎯 Executive Marketing Strategy Matrix")
    
    # CHANGE: warns when the labels below no longer match the chosen K
    if num_clusters != 5:
        st.info("These strategy labels are written for K = 5. Set K to 5 in the sidebar to match.")
    
    st.markdown("""
    When $K=5$, the data engine maps perfectly to these specific executive blueprints:
    
    * **👑 Cluster ID 1 - The High-Value VIPs:** High Income, High Spending. 
      * *Strategy:* Enroll in tier-1 premium rewards, invite to closed-door VIP previews, and display luxury lifestyle items.
    * **🌸 Cluster ID 2 - The Trend-Chasers/Students:** Low Income, High Spending.
      * *Strategy:* Target with flash sales, trending social-media items, and aesthetic impulse-buy displays.
    * **💼 Cluster ID 3 - The High-Earning Savers:** High Income, Low Spending.
      * *Strategy:* Provide utility-driven messaging, family-focused value offers, and high-durability campaign points.
    * **☕ Cluster ID 0 - The Stable Core Shoppers:** Average Income, Average Spending.
      * *Strategy:* Maintain baseline engagement via generic newsletter subscriptions, standard store discounts, and holiday promos.
    * **🪙 Cluster ID 4 - The Budget-Conscious:** Low Income, Low Spending.
      * *Strategy:* Low-cost loyalty perks, clearance offers and value bundles.
    """)

