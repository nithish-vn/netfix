import os
import ast
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import scripts.data_pipeline as dp

# Streamlit compatibility shim: provide `cache_data` fallback for older Streamlit
if not hasattr(st, "cache_data"):
    cache_data = getattr(st, "cache", lambda *a, **k: (lambda f: f))
else:
    cache_data = st.cache_data

# Set Page Config
st.set_page_config(
    page_title="Netflix Content Analytics & Recommendation System",
    page_icon="🍿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Main background and font */
    .main {
        background-color: #141414;
        color: #FFFFFF;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    
    /* Title and Section Headers */
    h1, h2, h3 {
        color: #E50914 !important;
        font-weight: 800;
    }
    
    /* Metrics glassmorphism boxes */
    .metric-box {
        background: linear-gradient(135deg, rgba(31,31,31,0.9) 0%, rgba(20,20,20,0.95) 100%);
        border: 1px solid #333333;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.5);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .metric-box:hover {
        transform: translateY(-5px);
        border-color: #E50914;
        box-shadow: 0 12px 24px rgba(229,9,20,0.15);
    }
    .metric-val {
        font-size: 36px;
        font-weight: 800;
        color: #E50914;
        margin-bottom: 5px;
    }
    .metric-label {
        font-size: 14px;
        font-weight: 600;
        color: #CCCCCC;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Netflix Card Styling for Recommendation Results */
    .netflix-card {
        background-color: #1F1F1F;
        border-left: 6px solid #E50914;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 6px 12px rgba(0,0,0,0.4);
        transition: all 0.3s ease-in-out;
    }
    .netflix-card:hover {
        transform: scale(1.015);
        background-color: #262626;
        box-shadow: 0 10px 20px rgba(229, 9, 20, 0.2);
    }
    .card-title {
        font-size: 20px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .card-meta {
        font-size: 13px;
        color: #AAAAAA;
        margin-bottom: 12px;
    }
    .meta-tag {
        background-color: #333333;
        color: #EEEEEE;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        margin-right: 5px;
        font-weight: bold;
    }
    .meta-tag-rating {
        background-color: #E50914;
        color: #FFFFFF;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        margin-right: 5px;
        font-weight: bold;
    }
    .card-desc {
        font-size: 14px;
        color: #DDDDDD;
        line-height: 1.5;
        margin-bottom: 12px;
    }
    .card-people {
        font-size: 12px;
        color: #999999;
    }
    .match-badge {
        background-color: #2db757;
        color: white;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 800;
        font-size: 12px;
    }
    
    /* Custom HTML Table Styling */
    table.dataframe {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        font-size: 14px;
        background-color: #1F1F1F;
        color: #FFFFFF;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #333333;
    }
    table.dataframe th {
        background-color: #E50914;
        color: #FFFFFF;
        text-align: left;
        font-weight: bold;
        padding: 12px 15px;
        border: none;
    }
    table.dataframe td {
        padding: 12px 15px;
        border-bottom: 1px solid #2D2D2D;
        color: #DDDDDD;
    }
    table.dataframe tr:hover {
        background-color: #262626;
    }
</style>
""", unsafe_allow_html=True)

# Load data helper (no caching to avoid hashing issues)
def get_dashboard_data():
    try:
        df = dp.load_and_clean_data()
    except FileNotFoundError:
        # Fallback if raw file missing during launch, trigger download
        import scripts.download_data as dd
        dd.download_dataset()
        df = dp.load_and_clean_data()
    
    # Parse list column representation
    def parse_genre_list(val):
        if isinstance(val, list):
            return val
        try:
            return ast.literal_eval(val)
        except:
            return [g.strip() for g in val.split(',')]
            
    df['genre_list'] = df['genre_list'].apply(parse_genre_list)
    return df

# Initialize Data
df = get_dashboard_data()

# ----------------- SIDEBAR CONTENT -----------------
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg", width=180)
st.sidebar.title("Navigation & Filters")
st.sidebar.write("Explore Netflix's library and get custom recommendations.")

# Shared Filters in Sidebar to display summary stats for subset
st.sidebar.markdown("---")
st.sidebar.subheader("Global Catalog Filter")
selected_type = st.sidebar.selectbox("Content Type", ["All", "Movie", "TV Show"])
all_genres_list = sorted(list(set([g for sublist in df['genre_list'] for g in sublist])))
selected_genres = st.sidebar.multiselect("Filter Genres", all_genres_list)

# Filter dataframe based on sidebar selections for summary
filtered_df = df.copy()
if selected_type != "All":
    filtered_df = filtered_df[filtered_df['type'] == selected_type]
if selected_genres:
    filtered_df = filtered_df[filtered_df['genre_list'].apply(lambda x: any(g in selected_genres for g in x))]

# ----------------- HEADER & KPIS -----------------
st.title("🍿 Netflix Content Analytics & Recommendation System")
st.write("An end-to-end data analytics and recommendation dashboard exploring Netflix's global titles dataset.")

# Key Performance Indicators (KPIs)
tot_cnt = len(filtered_df)
movies_cnt = len(filtered_df[filtered_df['type'] == 'Movie'])
tv_cnt = len(filtered_df[filtered_df['type'] == 'TV Show'])

# Calculate averages
movie_durations = filtered_df[filtered_df['type'] == 'Movie']['duration_numeric']
avg_movie_dur = int(movie_durations.mean()) if not movie_durations.empty else 0

tv_seasons = filtered_df[filtered_df['type'] == 'TV Show']['duration_numeric']
avg_tv_seasons = round(tv_seasons.mean(), 1) if not tv_seasons.empty else 0.0

# Render KPIs
kpi_cols = st.columns(4)
with kpi_cols[0]:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{tot_cnt:,}</div><div class="metric-label">Selected Titles</div></div>', unsafe_allow_html=True)
with kpi_cols[1]:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{movies_cnt:,}</div><div class="metric-label">Movies</div></div>', unsafe_allow_html=True)
with kpi_cols[2]:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{tv_cnt:,}</div><div class="metric-label">TV Shows</div></div>', unsafe_allow_html=True)
with kpi_cols[3]:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{avg_movie_dur}m / {avg_tv_seasons}s</div><div class="metric-label">Avg Runtime / Seasons</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ----------------- TABS -----------------
tab_eda, tab_catalog, tab_recommender = st.tabs([
    "📊 Exploratory Data Analysis", 
    "🔍 Interactive Content Catalog", 
    "🎯 Personalized Recommendations"
])

# ================= TAB 1: EDA =================
with tab_eda:
    st.header("Exploratory Data Analysis Dashboard")
    st.write("Visualize patterns, distributions, and trends in Netflix's content.")

    # Row 1: Type Distribution & Top Genres
    row1_cols = st.columns(2)
    
    with row1_cols[0]:
        # Donut Chart for Movies vs TV Shows
        type_counts = filtered_df['type'].value_counts().reset_index()
        type_counts.columns = ['Type', 'Count']
        fig_type = px.pie(
            type_counts, 
            values='Count',
            names='Type', 
            title='Movies vs TV Shows Ratio',
            hole=0.45,
            color='Type',
            color_discrete_map={'Movie': '#E50914', 'TV Show': '#564D4D'}
        )
        fig_type.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            legend=dict(orientation="h", y=0.01, x=0.3)
        )
        st.plotly_chart(fig_type, use_container_width=True)
        
    with row1_cols[1]:
        # Top 15 Genres
        genre_stats = dp.get_genre_stats(filtered_df).head(15)
        fig_genre = px.bar(
            genre_stats,
            x='Count',
            y='Genre',
            orientation='h',
            title='Top 15 Genres Distribution',
            color='Count',
            color_continuous_scale=['#564D4D', '#E50914']
        )
        fig_genre.update_layout(
            yaxis={'categoryorder':'total ascending'},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_genre, use_container_width=True)

    st.markdown("---")
    
    # Row 2: Growth Over Time & Top Countries
    row2_cols = st.columns(2)
    
    with row2_cols[0]:
        # Content Added by Year
        year_stats = filtered_df.groupby(['year_added', 'type']).size().reset_index(name='count')
        # Only show 2008 onwards for clarity
        year_stats = year_stats[year_stats['year_added'] >= 2008]
        fig_years = px.line(
            year_stats,
            x='year_added',
            y='count',
            color='type',
            title='Content Growth Over Time (Added Year)',
            color_discrete_map={'Movie': '#E50914', 'TV Show': '#CCCCCC'},
            markers=True
        )
        fig_years.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            xaxis=dict(showgrid=False, title='Year Added'),
            yaxis=dict(showgrid=True, gridcolor='#2D2D2D', title='Titles Added'),
            legend=dict(orientation="h", y=1.1, x=0.3)
        )
        st.plotly_chart(fig_years, use_container_width=True)
        
    with row2_cols[1]:
        # Top Countries
        filtered_df['primary_country'] = filtered_df['country'].apply(lambda x: str(x).split(',')[0].strip())
        country_stats = filtered_df[filtered_df['primary_country'] != 'Unknown']['primary_country'].value_counts().reset_index()
        country_stats.columns = ['Country', 'Count']
        top_countries = country_stats.head(10)
        
        fig_country = px.bar(
            top_countries,
            x='Count',
            y='Country',
            orientation='h',
            title='Top 10 Content Producing Countries',
            color='Count',
            color_continuous_scale=['#564D4D', '#E50914']
        )
        fig_country.update_layout(
            yaxis={'categoryorder':'total ascending'},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_country, use_container_width=True)

    st.markdown("---")
    
    # Row 3: Age Ratings & Durations
    row3_cols = st.columns(2)
    
    with row3_cols[0]:
        # Rating Distribution
        rating_counts = filtered_df['rating'].value_counts().reset_index()
        rating_counts.columns = ['Rating', 'Count']
        top_ratings = rating_counts.head(7)
        others_cnt = rating_counts.iloc[7:]['Count'].sum() if len(rating_counts) > 7 else 0
        if others_cnt > 0:
            top_ratings = pd.concat([top_ratings, pd.DataFrame([{'Rating': 'Others', 'Count': others_cnt}])], ignore_index=True)
            
        fig_rating = px.pie(
            top_ratings,
            values='Count',
            names='Rating',
            title='Content Age Ratings Distribution',
            hole=0.45,
            color_discrete_sequence=px.colors.sequential.Reds_r
        )
        fig_rating.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            legend=dict(orientation="h", y=-0.1, x=0.1)
        )
        st.plotly_chart(fig_rating, use_container_width=True)
        
    with row3_cols[1]:
        # Duration distribution
        sub_type = st.radio("Show Runtime Distribution for:", ["Movies (Minutes)", "TV Shows (Seasons)"], horizontal=True)
        if "Movies" in sub_type:
            movie_durs = filtered_df[filtered_df['type'] == 'Movie']
            fig_dur = px.histogram(
                movie_durs,
                x='duration_numeric',
                nbins=30,
                title='Movie Runtime Distribution (Minutes)',
                color_discrete_sequence=['#E50914'],
                labels={'duration_numeric': 'Runtime (min)'}
            )
            fig_dur.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#FFFFFF',
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#2D2D2D', title='Count')
            )
        else:
            tv_seasons_stats = filtered_df[filtered_df['type'] == 'TV Show']['duration_numeric'].value_counts().reset_index()
            tv_seasons_stats.columns = ['Seasons', 'Count']
            tv_seasons_stats = tv_seasons_stats.sort_values(by='Seasons')
            fig_dur = px.bar(
                tv_seasons_stats,
                x='Seasons',
                y='Count',
                title='TV Show Seasons Count Distribution',
                color_discrete_sequence=['#564D4D']
            )
            fig_dur.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#FFFFFF',
                xaxis=dict(tickmode='linear', showgrid=False, title='Seasons'),
                yaxis=dict(showgrid=True, gridcolor='#2D2D2D', title='Count')
            )
        st.plotly_chart(fig_dur, use_container_width=True)

    st.markdown("---")
    
    # Row 4: Heatmap Genre vs Rating & Choropleth Map
    row4_cols = st.columns(2)
    
    with row4_cols[0]:
        # Heatmap of top 10 genres and standard ratings
        top_10_genres = dp.get_genre_stats(filtered_df).head(10)['Genre'].tolist()
        standard_ratings = ['TV-MA', 'TV-14', 'TV-PG', 'R', 'PG-13', 'TV-G', 'PG']
        
        heatmap_data = filtered_df[filtered_df['rating'].isin(standard_ratings)].copy()
        
        heatmap_rows = []
        for _, row in heatmap_data.iterrows():
            for g in row['genre_list']:
                if g in top_10_genres:
                    heatmap_rows.append({'Genre': g, 'Rating': row['rating']})
                    
        if heatmap_rows:
            heatmap_df = pd.DataFrame(heatmap_rows)
            pivot_df = heatmap_df.groupby(['Genre', 'Rating']).size().unstack(fill_value=0)
            
            fig_heatmap = px.imshow(
                pivot_df,
                labels=dict(x="Age Rating", y="Genre", color="Count"),
                x=pivot_df.columns,
                y=pivot_df.index,
                title="Heatmap of Content Genre vs Rating Distribution",
                color_continuous_scale='Reds'
            )
            fig_heatmap.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#FFFFFF'
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        else:
            st.info("No content matches top genres and ratings in the current filter.")
            
    with row4_cols[1]:
        # Choropleth Global Map
        fig_map = px.choropleth(
            country_stats,
            locations='Country',
            locationmode='country names',
            color='Count',
            title='Global Content Producing Countries Map',
            color_continuous_scale='Reds'
        )
        fig_map.update_layout(
            geo=dict(
                bgcolor='rgba(0,0,0,0)', 
                lakecolor='#141414', 
                landcolor='#242424', 
                showocean=True, 
                oceancolor='#141414',
                showcountries=True,
                countrycolor='#444444'
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF',
            margin=dict(l=0, r=0, t=40, b=0),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_map, use_container_width=True)

# ================= TAB 2: CATALOG =================
with tab_catalog:
    st.header("Interactive Netflix Content Catalog")
    st.write("Browse and search Netflix's titles using multiple filters.")
    
    # Inline sub-filters for catalog page
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        search_query = st.text_input("🔍 Search by Title or Keyword")
    with col_c2:
        countries_list = sorted(list(set(df['country'].dropna().apply(lambda x: [c.strip() for c in x.split(',')]).sum())))
        selected_countries = st.multiselect("Select Countries", countries_list)
    with col_c3:
        all_ratings_list = sorted(list(df['rating'].unique()))
        selected_ratings = st.multiselect("Select Age Ratings", all_ratings_list)
        
    year_range = st.slider(
        "Select Release Year Range", 
        int(df['release_year'].min()), 
        int(df['release_year'].max()), 
        (2010, int(df['release_year'].max()))
    )
    
    # Filter catalog
    catalog_df = df.copy()
    if selected_type != "All":
        catalog_df = catalog_df[catalog_df['type'] == selected_type]
    if selected_genres:
        catalog_df = catalog_df[catalog_df['genre_list'].apply(lambda x: any(g in selected_genres for g in x))]
    if search_query:
        catalog_df = catalog_df[
            catalog_df['title'].str.contains(search_query, case=False, na=False) |
            catalog_df['description'].str.contains(search_query, case=False, na=False)
        ]
    if selected_countries:
        catalog_df = catalog_df[catalog_df['country'].apply(
            lambda x: any(c.strip() in selected_countries for c in str(x).split(',')) if pd.notnull(x) else False
        )]
    if selected_ratings:
        catalog_df = catalog_df[catalog_df['rating'].isin(selected_ratings)]
        
    catalog_df = catalog_df[
        (catalog_df['release_year'] >= year_range[0]) & 
        (catalog_df['release_year'] <= year_range[1])
    ]
    
    # Display clean table with pagination
    st.markdown(f"**Found {len(catalog_df):,} titles matching filters.**")
    
    if not catalog_df.empty:
        col_p1, col_p2 = st.columns([1, 2])
        with col_p1:
            items_per_page = st.selectbox("Rows per page", [10, 25, 50, 100], index=1, key="catalog_items_per_page")
        with col_p2:
            total_pages = max(1, (len(catalog_df) - 1) // items_per_page + 1)
            page_number = st.number_input(f"Page (1 to {total_pages})", min_value=1, max_value=total_pages, value=1, key="catalog_page_num")
            
        start_idx = (page_number - 1) * items_per_page
        end_idx = start_idx + items_per_page
        
        display_cols = ['type', 'title', 'director', 'country', 'release_year', 'rating', 'duration', 'listed_in']
        html_table = catalog_df[display_cols].iloc[start_idx:end_idx].rename(columns={
            'type': 'Type', 'title': 'Title', 'director': 'Director', 'country': 'Country',
            'release_year': 'Release Year', 'rating': 'Rating', 'duration': 'Duration', 'listed_in': 'Genres'
        }).to_html(classes='dataframe', index=False)
        st.markdown(html_table, unsafe_allow_html=True)
    else:
        st.info("No titles found matching the selected filters.")
    
    # Download as CSV Button
    csv_data = catalog_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv_data,
        file_name="netflix_catalog_filtered.csv",
        mime="text/csv"
    )

# ================= TAB 3: RECOMMENDER =================
with tab_recommender:
    st.header("Netflix Content Recommender Engine")
    
    recommender_mode = st.radio(
        "Choose Recommendation Method:",
        ["🎯 Genre Profile Matching", "🍿 Similar Content Search (Advanced Content Similarity)"],
        horizontal=True
    )
    
    if recommender_mode == "🎯 Genre Profile Matching":
        st.subheader("Personalized Genre Recommendation Profile")
        st.write("Select your favorite genres and let the engine score titles based on your matching profile.")
        
        # User input selections
        user_fav_genres = st.multiselect(
            "What are your favorite genres? (Select one or more)", 
            all_genres_list,
            default=["Action & Adventure", "Sci-Fi & Fantasy"] if "Action & Adventure" in all_genres_list else []
        )
        
        rec_type = st.selectbox("Preferred Format:", ["All", "Movie", "TV Show"], key="rec_format_select")
        top_k = st.slider("Number of recommendations:", 5, 30, 10, key="rec_k_slider")
        
        if st.button("Generate Recommendations"):
            if not user_fav_genres:
                st.warning("Please select at least one genre to get recommendations!")
            else:
                with st.spinner("Calculating recommendation scores..."):
                    recs = dp.get_basic_recommendations(df, user_fav_genres, rec_type, top_k)
                    
                    if recs.empty:
                        st.info("No content matched the selected criteria.")
                    else:
                        st.success(f"Top recommendations based on: {', '.join(user_fav_genres)}")
                        
                        for _, row in recs.iterrows():
                            # Format details
                            score_pct = int(row['recommendation_score'] * 100)
                            genres_str = ", ".join(row['genre_list'])
                            
                            st.markdown(f"""
                            <div class="netflix-card">
                                <div class="card-title">
                                    <span>🍿 {row['title']}</span>
                                    <span class="match-badge">{score_pct}% Match</span>
                                </div>
                                <div class="card-meta">
                                    <span class="meta-tag-rating">{row['rating']}</span>
                                    <span class="meta-tag">{row['type']}</span>
                                    <span class="meta-tag">{row['release_year']}</span>
                                    <span class="meta-tag">{row['duration']}</span>
                                    <span style="margin-left: 10px; font-weight: bold; color: #E50914;">Genres: {genres_str}</span>
                                </div>
                                <div class="card-desc">{row['description']}</div>
                                <div class="card-people">
                                    <strong>Director:</strong> {row['director']} &nbsp;|&nbsp; <strong>Cast:</strong> {row['cast']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
    else:
        st.subheader("Similar Content Recommendation Search")
        st.write("Select a movie or TV show you enjoyed, and our engine will find 10 titles with similar descriptions, genres, directors, and casts.")
        
        # Select target title
        target_title = st.selectbox(
            "Search and select a movie/TV show:",
            sorted(df['title'].tolist()),
            index=0
        )
        
        rec_type_adv = st.selectbox("Format of Recommended Titles:", ["All", "Movie", "TV Show"], key="rec_format_adv")
        top_k_adv = st.slider("Number of recommendations:", 5, 20, 10, key="rec_k_adv")
        
        if st.button("Find Similar Titles"):
            with st.spinner("Running TF-IDF and calculating cosine similarities..."):
                recs_adv = dp.get_advanced_recommendations(df, target_title, rec_type_adv, top_k_adv)
                
                if recs_adv.empty:
                    st.error("Could not find similarities. Check the title select value.")
                else:
                    st.success(f"Recommendations for titles similar to: **{target_title}**")
                    
                    for _, row in recs_adv.iterrows():
                        sim_pct = int(row['similarity_score'] * 100)
                        genres_str = ", ".join(row['genre_list'])
                        
                        st.markdown(f"""
                        <div class="netflix-card">
                            <div class="card-title">
                                <span>🍿 {row['title']}</span>
                                <span class="match-badge" style="background-color:#E50914;">{sim_pct}% Similarity</span>
                            </div>
                            <div class="card-meta">
                                <span class="meta-tag-rating">{row['rating']}</span>
                                <span class="meta-tag">{row['type']}</span>
                                <span class="meta-tag">{row['release_year']}</span>
                                <span class="meta-tag">{row['duration']}</span>
                                <span style="margin-left: 10px; font-weight: bold; color: #CCCCCC;">Genres: {genres_str}</span>
                            </div>
                            <div class="card-desc">{row['description']}</div>
                            <div class="card-people">
                                <strong>Director:</strong> {row['director']} &nbsp;|&nbsp; <strong>Cast:</strong> {row['cast']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #777777; font-size: 12px;'>Netflix Data Analysis and Genre-Based Recommendation System &copy; 2026</p>", unsafe_allow_html=True)
