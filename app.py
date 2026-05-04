import streamlit as st
import preprocessor, helper
import matplotlib.pyplot as plt
import plotly.express as px

st.title("🚀 WhatsApp AI Analyzer")

uploaded_file = st.sidebar.file_uploader("Upload Chat File")

if uploaded_file:

    data = uploaded_file.getvalue().decode("utf-8")
    df = preprocessor.preprocess(data)

    if df.empty:
        st.error("Invalid chat format")
        st.stop()

    # USERS
    user_list = df['user'].unique().tolist()
    user_list = [u for u in user_list if u != 'group_notification']
    user_list.insert(0,"Overall")

    selected_user = st.sidebar.selectbox("User", user_list)

    # ---------- STATS ----------
    st.header("📊 Stats")
    num_messages, words, media, links = helper.fetch_stats(selected_user, df)

    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Messages", num_messages)
    col2.metric("Words", words)
    col3.metric("Media", media)
    col4.metric("Links", links)

    # ---------- WORDCLOUD ----------
    st.header("☁️ Wordcloud")
    wc = helper.create_wordcloud(selected_user, df)
    if wc:
        fig,ax = plt.subplots()
        ax.imshow(wc)
        ax.axis("off")
        st.pyplot(fig)

    # ---------- MOST COMMON WORDS ----------
    st.header("📌 Most Common Words")
    common_df = helper.most_common_words(selected_user, df)

    if not common_df.empty:
        fig, ax = plt.subplots()
        ax.barh(common_df[0], common_df[1])
        ax.invert_yaxis()
        st.pyplot(fig)

    # ---------- SENTIMENT ----------
    st.header("😊 Sentiment")
    pos,neg,neu = helper.sentiment_analysis(df)
    st.write(f"Positive: {pos} | Negative: {neg} | Neutral: {neu}")

    # ---------- HEATMAP ----------
    st.header("🔥 Activity Heatmap")

    heatmap = df.pivot_table(
        index='day_name',
        columns='period',
        values='message',
        aggfunc='count'
    ).fillna(0)

    if not heatmap.empty:
        fig = px.imshow(
            heatmap,
            labels=dict(x="Time Period", y="Day", color="Messages"),
            aspect="auto"
        )
        st.plotly_chart(fig)

    # ---------- SEARCH ----------
    keyword = st.sidebar.text_input("Search")

    if keyword:
        filtered = df[df['message'].str.contains(keyword, case=False, na=False)]
        st.dataframe(filtered)

    # ---------- STREAK ----------
    st.header("📈 Streak")
    st.metric("Longest Streak", helper.conversation_streak(df))

    # ---------- DOMAIN ----------
    st.header("🔗 Domains")
    domains = helper.link_domains(df)
    if not domains.empty:
        st.bar_chart(domains)

    # ---------- ML ----------
    st.header("🤖 ML Prediction")
    st.metric("Next Message Length", helper.predict_length(df))