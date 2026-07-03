import os
import re
import pandas as pd
import numpy as np

# Set standard paths relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "netflix_titles.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_cleaned.csv")

def load_and_clean_data(file_path=RAW_DATA_PATH):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw data file not found at: {file_path}. Please run download_data.py first.")
    
    df = pd.read_csv(file_path)
    
    # 1. Handle swapped Rating / Duration values
    # In some records, duration is accidentally in the rating column (e.g. '74 min', '84 min', '3 Seasons')
    is_duration_in_rating = df['rating'].str.contains('min|Season|Seasons', na=False)
    
    # Where duration is null but rating has duration info, copy rating to duration and set rating to Unknown
    mask = df['duration'].isnull() & is_duration_in_rating
    df.loc[mask, 'duration'] = df.loc[mask, 'rating']
    df.loc[mask, 'rating'] = 'Unknown'
    
    # 2. Fill standard missing values
    df['director'] = df['director'].fillna('Unknown')
    df['cast'] = df['cast'].fillna('Unknown')
    df['country'] = df['country'].fillna('Unknown')
    df['rating'] = df['rating'].fillna('Unknown')
    
    # Fix standard missing values for duration
    # If duration is still null, fill based on type
    movie_mask = (df['type'] == 'Movie') & df['duration'].isnull()
    tv_mask = (df['type'] == 'TV Show') & df['duration'].isnull()
    df.loc[movie_mask, 'duration'] = '90 min'
    df.loc[tv_mask, 'duration'] = '1 Season'
    
    # 3. Normalize dates
    df['date_added'] = df['date_added'].str.strip()
    df['date_parsed'] = pd.to_datetime(df['date_added'], format='%B %d, %Y', errors='coerce')
    # Extract year and month added for trends, filling nulls with release_year
    df['year_added'] = df['date_parsed'].dt.year.fillna(df['release_year']).astype(int)
    df['month_added'] = df['date_parsed'].dt.strftime('%B').fillna('Unknown')
    
    # 4. Clean and Split Genres (listed_in)
    # listed_in is a comma-separated string of genres
    df['genre_list'] = df['listed_in'].apply(lambda x: [g.strip() for g in x.split(',')])
    
    # 5. Extract duration values as numbers for numerical analysis
    def parse_duration_val(row):
        val = str(row['duration']).split()[0]
        try:
            return int(val)
        except ValueError:
            return 0
    df['duration_numeric'] = df.apply(parse_duration_val, axis=1)
    
    # Save the processed dataset
    processed_dir = os.path.dirname(PROCESSED_DATA_PATH)
    os.makedirs(processed_dir, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned dataset saved successfully to: {PROCESSED_DATA_PATH}")
    return df

def get_genre_stats(df):
    """
    Expands the list of genres and calculates frequencies.
    """
    all_genres = []
    for g_list in df['genre_list']:
        all_genres.extend(g_list)
        
    genre_series = pd.Series(all_genres)
    genre_counts = genre_series.value_counts().reset_index()
    genre_counts.columns = ['Genre', 'Count']
    return genre_counts

def get_basic_recommendations(df, selected_genres, content_type=None, top_n=10):
    """
    Module 4: User Preference and Recommendation Logic.
    Score = (Number of Matching Genres) / (Total Genres of Title)
    """
    if not selected_genres:
        return pd.DataFrame()
    
    # Filter by type if provided
    filtered_df = df.copy()
    if content_type in ['Movie', 'TV Show']:
        filtered_df = filtered_df[filtered_df['type'] == content_type]
        
    selected_set = set(selected_genres)
    
    def calculate_score(row):
        title_genres = set(row['genre_list'])
        matching = title_genres.intersection(selected_set)
        if not title_genres:
            return 0.0
        return len(matching) / len(title_genres)
        
    filtered_df['recommendation_score'] = filtered_df.apply(calculate_score, axis=1)
    
    # Filter out zero matching scores
    recommended = filtered_df[filtered_df['recommendation_score'] > 0]
    
    # Sort by score (descending), then release_year (descending), and title
    recommended = recommended.sort_values(
        by=['recommendation_score', 'release_year', 'title'], 
        ascending=[False, False, True]
    )
    
    return recommended.head(top_n)


class SimpleTFIDF:
    """
    A lightweight, pure Python/NumPy TF-IDF implementation
    to avoid compiler/dependency issues with scikit-learn on 32-bit Python.
    """
    def __init__(self, max_features=1500):
        self.max_features = max_features
        self.idf = {}
        self.vocabulary = {}
        
    def _tokenize(self, text):
        if not isinstance(text, str):
            return []
        text = text.lower()
        words = re.findall(r'\b[a-z0-9]{2,}\b', text) # words with length >= 2
        # Standard English stop words
        stopwords = {
            'the', 'and', 'a', 'of', 'to', 'is', 'in', 'it', 'that', 'you', 'he', 'was', 'for', 'on', 'are', 
            'as', 'with', 'his', 'they', 'at', 'be', 'this', 'have', 'from', 'or', 'one', 'had', 'by', 'word', 
            'but', 'not', 'what', 'all', 'were', 'we', 'when', 'your', 'can', 'said', 'there', 'use', 'an', 
            'each', 'which', 'she', 'do', 'how', 'their', 'if', 'about', 'who', 'get', 'which', 'go', 'me',
            'my', 'make', 'about', 'know', 'will', 'up', 'other', 'out', 'about', 'would', 'them', 'these'
        }
        return [w for w in words if w not in stopwords]

    def fit_transform(self, texts):
        tokenized_texts = [self._tokenize(t) for t in texts]
        
        # Count Document Frequencies (DF)
        df_counts = {}
        for tokens in tokenized_texts:
            for token in set(tokens):
                df_counts[token] = df_counts.get(token, 0) + 1
                
        # Pick top max_features by DF
        sorted_words = sorted(df_counts.items(), key=lambda x: x[1], reverse=True)
        top_words = [w[0] for w in sorted_words[:self.max_features]]
        self.vocabulary = {word: idx for idx, word in enumerate(top_words)}
        
        # Compute IDF
        num_docs = len(texts)
        for word, df in df_counts.items():
            if word in self.vocabulary:
                self.idf[word] = np.log((num_docs + 1) / (df + 1)) + 1.0
                
        # Create Sparse-like representations using numpy
        vectors = np.zeros((num_docs, len(self.vocabulary)), dtype=np.float32)
        for doc_idx, tokens in enumerate(tokenized_texts):
            tf = {}
            for token in tokens:
                if token in self.vocabulary:
                    tf[token] = tf.get(token, 0) + 1
            for token, freq in tf.items():
                word_idx = self.vocabulary[token]
                vectors[doc_idx, word_idx] = freq * self.idf[token]
                
        # Normalize for cosine similarity
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        return vectors / norms


def get_advanced_recommendations(df, target_title, content_type=None, top_n=10):
    """
    Module 5: Advanced Recommendation using Cosine Similarity on Title, Description, Genres, Director, and Cast.
    """
    # Filter by content type if provided, but make sure to keep target title
    temp_df = df.copy()
    
    # Find the target row
    target_rows = temp_df[temp_df['title'].str.lower() == target_title.lower()]
    if target_rows.empty:
        # Try a substring search as fallback
        target_rows = temp_df[temp_df['title'].str.contains(target_title, case=False, na=False)]
        if target_rows.empty:
            return pd.DataFrame()
            
    target_idx = target_rows.index[0]
    target_row = temp_df.loc[target_idx]
    
    # If content_type is selected, we filter candidate recommendations to that type,
    # but we must retain the target itself to compute similarity.
    if content_type in ['Movie', 'TV Show']:
        # Filter all except target title index
        temp_df = temp_df[(temp_df['type'] == content_type) | (temp_df.index == target_idx)]
        # Refresh target index in filtered df
        target_idx_in_filtered = temp_df.index.get_loc(target_idx)
    else:
        target_idx_in_filtered = temp_df.index.get_loc(target_idx)
        
    # Build text corpus for TF-IDF
    # Combine relevant metadata: title, description, listed_in, director, cast
    def build_metadata_soup(row):
        soup = f"{row['title']} {row['listed_in']} {row['description']} {row['director']} {row['cast']}"
        # Give extra weight to genres and title
        soup += f" {row['listed_in']} {row['title']}"
        return soup
        
    temp_df = temp_df.reset_index(drop=True)
    corpus = temp_df.apply(build_metadata_soup, axis=1).tolist()
    
    # Compute TF-IDF
    tfidf = SimpleTFIDF()
    tfidf_matrix = tfidf.fit_transform(corpus)
    
    # Calculate Cosine Similarity (Dot product of normalized vectors)
    target_vector = tfidf_matrix[target_idx_in_filtered]
    cosine_similarities = tfidf_matrix.dot(target_vector)
    
    # Add similarity scores to df
    temp_df['similarity_score'] = cosine_similarities
    
    # Exclude the target movie itself from recommendation list
    recommendations = temp_df.drop(index=target_idx_in_filtered)
    
    # Sort and return
    recommendations = recommendations.sort_values(by='similarity_score', ascending=False)
    return recommendations.head(top_n)

if __name__ == "__main__":
    # If run directly, test load and clean
    print("Testing data cleaning pipeline...")
    df = load_and_clean_data()
    print(f"Data shape: {df.shape}")
    print("\nSample Genre Statistics:")
    print(get_genre_stats(df).head())
