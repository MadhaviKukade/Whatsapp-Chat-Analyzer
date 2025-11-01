import streamlit as st
import preprocessor
import helper
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import plotly.express as px


from helper import emoji_count

st.sidebar.title('Whatsapp Chat Analyzer')

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader("Choose a file")
if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    data = bytes_data.decode('utf-8')
    df = preprocessor.preprocessor(data)

    # Fetch unique user
    user_list = df['user'].unique().tolist()
    user_list.remove('group_notification')
    user_list.sort()
    user_list.insert(0,'Overall')
    selected_user = st.sidebar.selectbox('Show analysis wrt',user_list)

    if st.sidebar.button('Show Analysis'):

        # Stats Area
        st.title('Top Statistics')
        num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user,df)
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.header('Total Messages')
            st.title(num_messages)

        with col2:
            st.header('Total Words')
            st.title(words)

        with col3:
            st.header('Media Shared')
            st.title(num_media_messages)

        with col4:
            st.header('Links Shared')
            st.title(num_links)

        # monthly timeline
        st.title("Monthly Timeline")
        timeline = helper.monthly_timeline(selected_user, df)
        fig, ax = plt.subplots()
        ax.plot(timeline['time'], timeline['message'], color='green')
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # daily timeline
        st.title("Daily Timeline")
        daily_timeline = helper.daily_timeline(selected_user, df)
        fig, ax = plt.subplots()
        ax.plot(daily_timeline['only_date'], daily_timeline['message'], color='black')
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # activity map
        st.title('Activity Map')
        col1, col2 = st.columns(2)

        with col1:
            st.header("Most busy day")
            busy_day = helper.week_activity_map(selected_user, df)
            fig, ax = plt.subplots()
            ax.bar(busy_day.index, busy_day.values, color='purple')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        with col2:
            st.header("Most busy month")
            busy_month = helper.month_activity_map(selected_user, df)
            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values, color='orange')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        st.title("Weekly Activity Map")
        user_heatmap = helper.activity_heatmap(selected_user, df)
        fig, ax = plt.subplots()
        ax = sns.heatmap(user_heatmap)
        st.pyplot(fig)

        # Finding the busiest users in the group (Group level)

        if selected_user == 'Overall':
            st.title('Most busy users')
            x,new_df = helper.most_busy_users(df)
            fig, ax = plt.subplots()

            col1, col2 = st.columns(2)

            with col1:
                ax.bar(x.index, x.values,color='Pink')
                plt.xticks(rotation='vertical')
                st.pyplot(fig)

            with col2:
                st.dataframe(new_df)

        # WordCloud
        st.title('Word Cloud')
        df_wc = helper.create_wordcloud(selected_user,df)
        fig, ax = plt.subplots()
        ax.imshow(df_wc)
        st.pyplot(fig)

        # Most Common Words
        st.title('Most Common Words')
        most_common_df = helper.most_common_words(selected_user,df)
        fig, ax = plt.subplots()
        ax.barh(most_common_df[0], most_common_df[1],color='Pink')
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # Emoji Analysis
        emoji_df = helper.emoji_count(selected_user, df)
        st.title("Emoji Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.dataframe(emoji_df)
        with col2:
            fig, ax = plt.subplots()
            ax.pie(emoji_df[1].head(), labels=emoji_df[0].head(), autopct="%0.2f")
            st.pyplot(fig)

        # Sentiment Analysis
        st.title("Sentiment Analysis")

        df, sentiment_counts = helper.sentiment_analysis(selected_user, df)

        col1, col2 = st.columns(2)

        with col1:
            st.dataframe(df[['user', 'message', 'sentiment_label']])

        with col2:
            fig, ax = plt.subplots()
            ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%0.2f%%",
                   colors=['lightgreen', 'lightblue', 'salmon'])
            st.pyplot(fig)

        # Emotion Detection
        st.title("Emotion Detection")
        df, emotion_counts = helper.emotion_analysis(selected_user, df)

        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(emotion_counts)
        with col2:
            fig, ax = plt.subplots()
            ax.pie(emotion_counts.values, labels=emotion_counts.index, autopct="%0.2f")
            st.pyplot(fig)

        # Social Network Graph
        st.title("Social Network Graph")

        G = helper.social_network_graph(df)

        if G is not None:
            fig, ax = plt.subplots(figsize=(8, 6))
            pos = nx.spring_layout(G, k=0.5, iterations=50)
            nx.draw(
                G, pos,
                with_labels=True,
                node_color="skyblue",
                node_size=1500,
                font_size=10,
                width=[d['weight'] for (_, _, d) in G.edges(data=True)],
                edge_color="gray",
                ax=ax
            )
            st.pyplot(fig)
        else:
            st.info("No user mentions found — graph could not be generated.")

        st.title("User Clustering (Behavior-Based)")

        cluster_df = helper.user_clustering(df)
        st.dataframe(cluster_df)

        fig = px.scatter(
            cluster_df,
            x='avg_word_count',
            y='night_activity_ratio',
            color='Cluster',
            hover_name='user',
            title="User Clusters Based on Behavior",
            labels={
                'avg_word_count': 'Average Word Count',
                'night_activity_ratio': 'Night Activity Ratio'
            }
        )
        fig.update_traces(marker=dict(size=10, opacity=0.8))
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={'displayModeBar': False, 'scrollZoom': False}
        )



