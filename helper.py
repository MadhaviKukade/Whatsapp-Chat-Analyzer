
from urlextract import URLExtract
from wordcloud import WordCloud
from collections import Counter
import pandas as pd
import emoji
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon')
from nrclex import NRCLex
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

extractor = URLExtract()
def fetch_stats(selected_user,df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    # 1. Fetch number of messages
    num_messages = df.shape[0]

    # 2. Fetch number of words
    words = []
    for message in df['message']:
        words.extend(message.split())

    # 3. Fetch number of media messages
    num_media_messages=df[df['message']=='<Media omitted>'].shape[0]

    # 4. Fetch number of links Shared
    links = []
    for message in df['message']:
        links.extend(extractor.find_urls(message))

    return num_messages, len(words), num_media_messages, len(links)

def most_busy_users(df):
    x = df['user'].value_counts().head()
    df = round(df['user'].value_counts() / df.shape[0] * 100, 2).reset_index().rename(
        columns={'user': 'name', 'count': 'percent'})
    return x, df

def create_wordcloud(selected_user,df):

    f = open('stop_hinglish.txt', 'r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>\n']

    def remove_stop_words(message):
        y = []
        for word in message.lower().split():
            if word not in stop_words:
                y.append(word)
        return " ".join(y)

    wc = WordCloud(width=500,height=500,min_font_size=10,background_color='white')
    temp['message'] = temp['message'].apply(remove_stop_words)
    df_wc = wc.generate(temp['message'].str.cat(sep=" "))
    return df_wc

def most_common_words(selected_user,df):

    f = open('stop_hinglish.txt', 'r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>']

    words = []

    for message in temp['message']:
        for word in message.lower().split():
            if word not in stop_words:
                words.append(word)

        most_common_df = pd.DataFrame(Counter(words).most_common(20))
    return most_common_df

def emoji_count(selected_user,df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emojis = []
    for message in df['message']:
        emojis.extend([c for c in message if emoji.is_emoji(c)])
    emoji_df = pd.DataFrame(Counter(emojis).most_common(len(Counter(emojis))))

    return emoji_df

def monthly_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()

    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))

    timeline['time'] = time

    return timeline

def daily_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    daily_timeline = df.groupby('only_date').count()['message'].reset_index()

    return daily_timeline

def week_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()

def month_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()

def activity_heatmap(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    user_heatmap = df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)

    return user_heatmap

    from nltk.sentiment.vader import SentimentIntensityAnalyzer

def sentiment_analysis(selected_user, df):
    sia = SentimentIntensityAnalyzer()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    sentiments = df['message'].apply(lambda x: sia.polarity_scores(x)['compound'])

    df['sentiment_score'] = sentiments
    df['sentiment_label'] = df['sentiment_score'].apply(
        lambda x: 'Positive' if x > 0.05 else ('Negative' if x < -0.05 else 'Neutral')
    )

    sentiment_counts = df['sentiment_label'].value_counts()

    return df, sentiment_counts

def emotion_analysis(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emotions = []

    for message in df['message']:
        emotion = NRCLex(message)
        # Pick top emotion if available
        if emotion.top_emotions:
            emotions.append(emotion.top_emotions[0][0])
        else:
            emotions.append('neutral')

    df['emotion'] = emotions
    emotion_counts = pd.Series(emotions).value_counts()

    return df, emotion_counts

def social_network_graph(df):
    """
    Creates a simple social interaction graph showing how often users mention each other.
    """
    # Filter out system messages
    temp = df[df['user'] != 'group_notification']

    # Initialize directed graph
    G = nx.DiGraph()

    # Build edges based on mentions
    for _, row in temp.iterrows():
        sender = row['user']
        message = row['message']

        # If message contains another user's name, add an edge
        for receiver in df['user'].unique():
            if receiver != sender and receiver in message:
                if G.has_edge(sender, receiver):
                    G[sender][receiver]['weight'] += 1
                else:
                    G.add_edge(sender, receiver, weight=1)

    # If graph is empty (no mentions), handle gracefully
    if len(G.edges) == 0:
        return None

    return G


def user_clustering(df, num_clusters=3):
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '']

    # Calculate time difference between messages
    temp['time_diff'] = temp['date'].diff().dt.total_seconds() / 60

    temp['prev_user'] = temp['user'].shift()
    temp.loc[temp['user'] != temp['prev_user'], 'time_diff'] = np.nan

    # Hour and day-based features
    temp['hour'] = temp['date'].dt.hour
    temp['is_night'] = temp['hour'].apply(lambda x: 1 if (x >= 22 or x <= 6) else 0)
    temp['day'] = temp['date'].dt.dayofweek
    temp['is_weekend'] = temp['day'].apply(lambda x: 1 if x >= 5 else 0)

    # Word-level features
    temp['word_count'] = temp['message'].apply(lambda x: len(str(x).split()))
    temp['question'] = temp['message'].apply(lambda x: 1 if '?' in str(x) else 0)
    temp['unique_word_ratio'] = temp['message'].apply(
        lambda x: len(set(str(x).split())) / len(str(x).split()) if len(str(x).split()) > 0 else 0
    )

    # Aggregate features per user
    user_features = temp.groupby('user').agg({
        'time_diff': 'mean',
        'is_night': 'mean',
        'is_weekend': 'mean',
        'word_count': 'mean',
        'question': 'mean',
        'unique_word_ratio': 'mean'
    }).rename(columns={
        'time_diff': 'avg_response_time',
        'is_night': 'night_activity_ratio',
        'is_weekend': 'weekend_ratio',
        'word_count': 'avg_word_count',
        'question': 'question_ratio',
        'unique_word_ratio': 'unique_word_ratio'
    }).reset_index()

    user_features.fillna(0, inplace=True)

    # Normalize and cluster
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(user_features.drop(columns=['user']))
    if len(user_features) >= 3:
        kmeans = KMeans(n_clusters=3, random_state=42)
        user_features['Cluster'] = kmeans.fit_predict(X_scaled)
    else:
        user_features['Cluster'] = 0  # assign all to one cluster

    return user_features
