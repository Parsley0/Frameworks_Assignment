import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

st.set_page_config(layout='wide', page_title='CORD-19 Data Explorer')

st.title('CORD-19 Data Explorer')
st.write('Simple exploration of COVID-19 research papers (using cleaned_metadata.csv)')

@st.cache_data
def load_data(path='cleaned_metadata.csv'):
    df = pd.read_csv(path, low_memory=False)
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
    else:
        if 'year' in df.columns:
            df['year'] = pd.to_numeric(df['year'], errors='coerce')
    return df

df = load_data()

st.sidebar.header('Filters')
min_year = int(df['year'].min()) if df['year'].notna().any() else 2019
max_year = int(df['year'].max()) if df['year'].notna().any() else 2025
year_range = st.sidebar.slider('Select year range', min_year, max_year, (min_year, max_year))

filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

col1, col2 = st.columns([2,1])
with col1:
    st.subheader('Publications Over Time')
    papers_by_year = filtered['year'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8,4))
    papers_by_year.plot(kind='bar', ax=ax)
    ax.set_xlabel('Year'); ax.set_ylabel('Number of papers')
    st.pyplot(fig)

    st.subheader('Top Journals')
    if 'journal' in filtered.columns:
        top_j = filtered['journal'].value_counts().head(15)
        fig2, ax2 = plt.subplots(figsize=(8,4))
        top_j.plot(kind='bar', ax=ax2)
        ax2.set_xlabel('Journal'); ax2.set_ylabel('Count')
        st.pyplot(fig2)
    else:
        st.write('Journal column not available.')

with col2:
    st.subheader('Word Cloud of Titles')
    title_text = ' '.join(filtered['title'].dropna().astype(str).tolist())
    if title_text.strip() == '':
        st.write('No title text available for word cloud.')
    else:
        wc = WordCloud(width=600, height=300, background_color='white', stopwords=STOPWORDS).generate(title_text)
        fig3, ax3 = plt.subplots(figsize=(6,3))
        ax3.imshow(wc, interpolation='bilinear')
        ax3.axis('off')
        st.pyplot(fig3)

st.subheader('Sample of Filtered Data')
cols = [c for c in ['title','authors','journal','year'] if c in filtered.columns]
st.dataframe(filtered[cols].head(50))
