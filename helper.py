from urlextract import URLExtract
from wordcloud import WordCloud
import pandas as pd
from collections import Counter
import tldextract
from sklearn.linear_model import LinearRegression
import numpy as np

extract = URLExtract()

# ---------- BASIC STATS ----------
def fetch_stats(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    num_messages = df.shape[0]

    words = []
    for message in df['message'].dropna():
        words.extend(str(message).split())

    num_media_messages = df[df['message'] == '<Media omitted>\n'].shape[0]

    links = []
    for message in df['message'].dropna():
        links.extend(extract.find_urls(str(message)))

    return num_messages, len(words), num_media_messages, len(links)


# ---------- WORDCLOUD ----------
def create_wordcloud(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    text = df['message'].dropna().astype(str).str.cat(sep=" ")

    if text.strip() == "":
        return None

    wc = WordCloud(width=500, height=500, background_color='white')
    return wc.generate(text)


# ---------- MOST COMMON ----------
def most_common_words(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    words = []
    for message in df['message'].dropna():
        words.extend(str(message).lower().split())

    return pd.DataFrame(Counter(words).most_common(20))


# ---------- SENTIMENT (lightweight version) ----------
def sentiment_analysis(df):

    positive_words = ['good','great','happy','love','awesome','nice']
    negative_words = ['bad','sad','hate','angry','worst']

    pos = neg = neu = 0

    for msg in df['message'].dropna():
        msg = str(msg).lower()

        if any(word in msg for word in positive_words):
            pos += 1
        elif any(word in msg for word in negative_words):
            neg += 1
        else:
            neu += 1

    return pos, neg, neu


# ---------- STREAK ----------
def conversation_streak(df):

    df = df.sort_values('only_date')
    unique_days = df['only_date'].drop_duplicates()

    max_streak = 1
    current = 1

    for i in range(1, len(unique_days)):
        if (unique_days.iloc[i] - unique_days.iloc[i-1]).days == 1:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 1

    return max_streak


# ---------- DOMAIN ----------
def link_domains(df):

    domains = []

    for message in df['message'].dropna():
        urls = extract.find_urls(str(message))
        for url in urls:
            domains.append(tldextract.extract(url).domain)

    return pd.Series(domains).value_counts().head(10)


# ---------- ML ----------
def predict_length(df):

    df = df.copy()
    df['len'] = df['message'].astype(str).apply(len)

    X = np.arange(len(df)).reshape(-1,1)
    y = df['len']

    model = LinearRegression()
    model.fit(X,y)

    return int(model.predict([[len(df)+1]])[0])