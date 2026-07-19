import streamlit as st
import pandas as pd
import plotly.express as px


def show_analytics(text, top_words):
    st.divider()
    st.header("📊 Advanced Analytics")

    words = text.split()

    total_words = len(words)
    total_characters = len(text)
    total_sentences = text.count(".") + text.count("?") + text.count("!")
    reading_time = round(total_words / 200, 2)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("📄 Words", total_words)
    col2.metric("🔤 Characters", total_characters)
    col3.metric("📝 Sentences", total_sentences)
    col4.metric("📖 Reading Time", f"{reading_time} min")

    st.divider()

    show_top_words(top_words)


def show_top_words(top_words):
    st.subheader("📊 Top 10 Frequent Words")

    if not top_words:
        st.info("No word frequency data available.")
        return

    df = pd.DataFrame(top_words[:10], columns=["Word", "Count"])

    fig = px.bar(
        df,
        x="Word",
        y="Count",
        text="Count",
        color="Count",
        title="Top 10 Frequent Words"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🥧 Keyword Distribution")

    pie = px.pie(
        df,
        names="Word",
        values="Count",
        hole=0.4
    )

    st.plotly_chart(pie, use_container_width=True)

    st.divider()

    st.subheader("📋 Top Words Table")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def show_keywords(keywords):
    st.subheader("🔑 Important Keywords")

    if not keywords:
        st.info("No keywords available.")
        return

    df = pd.DataFrame(
        keywords,
        columns=["Keyword", "Score"]
    )

    fig = px.bar(
        df,
        x="Keyword",
        y="Score",
        text="Score",
        title="TF-IDF Keyword Scores"
    )

    st.plotly_chart(fig, use_container_width=True)


def show_dashboard(text=None, top_words=None, keywords=None):
    st.title("📊 Dashboard")

    if not text:
        st.warning("No PDF uploaded.")
        return

    # Dashboard Summary
    words = text.split()

    total_words = len(words)
    total_characters = len(text)
    total_sentences = text.count(".") + text.count("?") + text.count("!")
    reading_time = round(total_words / 200, 2)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("📄 Pages", st.session_state.total_pages)
    c2.metric("📝 Words", total_words)
    c3.metric("🔤 Characters", total_characters)
    c4.metric("📖 Reading Time", f"{reading_time} min")

    st.divider()

    # Analytics
    show_analytics(text, top_words)

    if keywords:
        st.divider()
        show_keywords(keywords)
