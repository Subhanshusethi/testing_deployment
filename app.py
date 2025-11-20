import streamlit as st
import pandas as pd
import plotly.express as px
import feedparser
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from datetime import datetime
import time

# Load model once and cache it
@st.cache_resource
def get_model():
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    return model, tokenizer

# Get news from RSS feed
def get_news_from_feed(url):
    try:
        feed = feedparser.parse(url)
        articles = []
        for entry in feed.entries:
            description = ""
            if hasattr(entry, 'summary'):
                description = entry.summary[:200]
            elif hasattr(entry, 'description'):
                description = entry.description[:200]
            
            pub_date = ""
            if hasattr(entry, 'published'):
                pub_date = entry.published
            elif hasattr(entry, 'updated'):
                pub_date = entry.updated
            
            articles.append({
                'title': entry.title,
                'link': entry.link,
                'source': url,
                'description': description,
                'published': pub_date
            })
        return articles
    except:
        return []

# Analyze sentiment
def check_sentiment(articles, model, tokenizer):
    if not articles:
        return articles

    titles = [a['title'] for a in articles]
    inputs = tokenizer(titles, return_tensors="pt", padding=True, truncation=True, max_length=512)

    with torch.no_grad():
        output = model(**inputs)

    # Get sentiment scores for confidence
    logits = output.logits
    probs = torch.softmax(logits, dim=1)
    sentiments = torch.argmax(logits, dim=1)
    labels = ['positive', 'negative', 'neutral']

    for i, article in enumerate(articles):
        article['sentiment'] = labels[sentiments[i]]
        article['confidence'] = round(float(probs[i].max().item()) * 100, 1)

    return articles


st.set_page_config(page_title="Sentiment Analysis", layout="wide")
st.title("Financial News Sentiment Analysis")

# Sidebar setup
st.sidebar.header("Settings")

# RSS feeds list
feeds = [
    'http://feeds.marketwatch.com/marketwatch/topstories/',
    'https://feeds.cnbc.com/cnbc/snw/',
    'https://feeds.reuters.com/news/finance',
    'https://feeds.bloomberg.com/markets/news.rss',
    'https://feeds.finance.yahoo.com/rss/2.0/headline',
]

st.sidebar.write(f"Analyzing {len(feeds)} RSS feeds")

# Add refresh timestamp
col1, col2 = st.sidebar.columns(2)
with col1:
    last_run = st.sidebar.empty()
with col2:
    refresh_time = st.sidebar.empty()

# Main app
if st.sidebar.button("Analyze Now"):
    st.write("Loading model...")
    model, tokenizer = get_model() #finbert

    all_articles = []

    # Get articles from all feeds
    st.write("Fetching articles...")
    for feed_url in feeds:
        articles = get_news_from_feed(feed_url)
        all_articles.extend(articles)

    # Check sentiment
    st.write(f"Analyzing {len(all_articles)} articles...")
    articles_with_sentiment = check_sentiment(all_articles, model, tokenizer)

    # Make dataframe
    df = pd.DataFrame(articles_with_sentiment)
    
    # Add timestamp
    df['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Show stats
    st.subheader("Results")
    col1, col2, col3, col4 = st.columns(4)

    pos = len(df[df['sentiment'] == 'positive'])
    neg = len(df[df['sentiment'] == 'negative'])
    neu = len(df[df['sentiment'] == 'neutral'])

    col1.metric("Total", len(df))
    col2.metric("Positive ", pos)
    col3.metric("Negative ", neg)
    col4.metric("Neutral ", neu)

    st.markdown("---")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["Charts", "Articles", "Download"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            # Pie chart
            sentiment_count = df['sentiment'].value_counts()
            # st.write("dataframe shape:", df.shape)
            # st.write(df.head(10))
            fig = px.pie(names=sentiment_count.index, values=sentiment_count.values,
                        title="Sentiment Distribution",
                        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Bar chart
            # st.write("dataframe shape:", df.shape)
            # st.write(df.head(10))
            fig = px.bar(x=sentiment_count.index, y=sentiment_count.values,
                        title="Count",
                        color=sentiment_count.index,
                        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Source distribution
        col1, col2 = st.columns(2)
        
        with col1:
            source_counts = df['source'].str.extract(r'https?://([^/]+)')[0].value_counts()
            fig = px.bar(x=source_counts.values, y=source_counts.index, orientation='h',
                        title="Articles by Source",
                        labels={'x': 'Count', 'y': 'Source'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            avg_conf = df.groupby('sentiment')['confidence'].mean()
            fig = px.bar(x=avg_conf.index, y=avg_conf.values,
                        title="Average Confidence by Sentiment",
                        color=avg_conf.index,
                        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'},
                        labels={'y': 'Confidence %'})
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.write("### Articles")

        # Filter by sentiment
        sentiment_filter = st.multiselect("Filter by sentiment",
                                         options=['positive', 'negative', 'neutral'],
                                         default=['positive', 'negative', 'neutral'])

        filtered = df[df['sentiment'].isin(sentiment_filter)].sort_values('confidence', ascending=False)

        for idx, row in filtered.iterrows():
            emoji = {'positive': '✅', 'negative': '❌', 'neutral': '⚪'}[row['sentiment']]
            source_name = row['source'].replace('http://', '').replace('https://', '').split('/')[0]
            
            st.write(f"{emoji} **{row['title'][:100]}**")
            
            col1, col2, col3 = st.columns(3)
            col1.caption(f"📰 {source_name}")
            col2.caption(f"Confidence: {row['confidence']}%")
            col3.caption(f"[Read →]({row['link']})")
            
            if row['description']:
                st.caption(f"_{row['description']}_")
            
            st.write("")

    with tab3:
        # Download
        csv = df.to_csv(index=False)
        st.download_button("Download CSV", csv, file_name="sentiment.csv", mime="text/csv")

        # Show table
        st.write("### Data")
        st.dataframe(df, use_container_width=True)
