import streamlit as st
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(
    page_title="Sentiment AI",
    page_icon="💬",
    layout="wide"
)


# Custom website styling
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
    color: #243b64;
}

.stApp p,
.stApp li,
.stApp label {
    color: #334155 !important;
}

.stApp h1,
.stApp h2,
.stApp h3 {
    color: #1e3a5f !important;
}

.stApp [data-testid="stMarkdownContainer"] {
    color: #334155 !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #243b64 !important;
}

.subtitle {
    color: #475569 !important;
    font-size: 17px;
}

.result-box {
    padding: 22px;
    border-radius: 12px;
    background-color: white;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_analyzer():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()


analyzer = load_analyzer()


def analyze_sentiment(text):
    scores = analyzer.polarity_scores(str(text))
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return label, compound, scores


# Sidebar
st.sidebar.title("💬 Sentiment AI")
st.sidebar.write("AI-Based Sentiment Analysis Tool")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Analyze Text", "Bulk Analysis", "About Project"]
)

st.sidebar.divider()
st.sidebar.caption("Developed as a Data Science Engineering project")


# HOME PAGE
if page == "Home":

    st.markdown(
        '<p class="main-title">💬 AI-Based Sentiment Analysis</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Understand opinions and emotions through text analysis.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Welcome to Sentiment AI")

    st.write("""
    Sentiment Analysis is a Natural Language Processing (NLP)
    technique used to identify opinions and emotions expressed
    in text.

    This application analyses text and classifies it into
    three categories: Positive, Negative and Neutral.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("😊 Positive")
        st.caption("Expresses happiness or satisfaction")

    with col2:
        st.error("☹️ Negative")
        st.caption("Expresses dissatisfaction or criticism")

    with col3:
        st.info("😐 Neutral")
        st.caption("Expresses no strong positive or negative emotion")

    st.divider()

    st.subheader("What can you do with this tool?")

    st.write("""
    - Analyse individual sentences and reviews.
    - Identify positive, negative and neutral sentiments.
    - View sentiment scores.
    - Upload multiple reviews using a CSV file.
    - Visualize sentiment distribution through charts.
    - Download analysed results.
    """)

    st.info("Select Analyze Text from the sidebar to get started.")


# SINGLE TEXT ANALYSIS
elif page == "Analyze Text":

    st.title("📝 Analyze Your Text")

    st.write(
        "Enter a sentence, customer review or social media comment."
    )

    user_text = st.text_area(
        "Enter your text:",
        placeholder="Example: The product is amazing and I love it!",
        height=150
    )

    if st.button("🔍 Analyze Sentiment", type="primary"):

        if user_text.strip():

            label, compound, scores = analyze_sentiment(user_text)

            st.subheader("Analysis Result")

            if label == "Positive":
                st.success("😊 Positive Sentiment")
            elif label == "Negative":
                st.error("☹️ Negative Sentiment")
            else:
                st.info("😐 Neutral Sentiment")

            col1, col2, col3 = st.columns(3)

            col1.metric("Compound Score", f"{compound:.3f}")
            col2.metric("Positive Score", f"{scores['pos']:.3f}")
            col3.metric("Negative Score", f"{scores['neg']:.3f}")

            st.subheader("Detailed Sentiment Scores")

            score_data = pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Score": [
                    scores["pos"],
                    scores["neu"],
                    scores["neg"]
                ]
            })

            st.bar_chart(
                score_data.set_index("Sentiment")
            )

            st.caption(
                "Compound score ranges from -1 (most negative) "
                "to +1 (most positive)."
            )

        else:
            st.warning("Please enter some text first.")


# BULK ANALYSIS
elif page == "Bulk Analysis":

    st.title("📊 Multiple Review Analysis")

    st.write(
        "Upload a CSV file containing a column named 'text'."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            if "text" not in data.columns:
                st.error(
                    "Your CSV must contain a column named 'text'."
                )

            elif data.empty:
                st.warning("The uploaded file is empty.")

            else:
                data["text"] = data["text"].fillna("").astype(str)

                results = data["text"].apply(analyze_sentiment)

                data["sentiment"] = results.apply(
                    lambda x: x[0]
                )

                data["compound_score"] = results.apply(
                    lambda x: x[1]
                )

                st.success("Analysis completed successfully!")

                st.subheader("Analysis Results")

                st.dataframe(
                    data,
                    use_container_width=True
                )

                counts = (
                    data["sentiment"]
                    .value_counts()
                    .reindex(
                        ["Positive", "Negative", "Neutral"],
                        fill_value=0
                    )
                )

                st.subheader("Sentiment Distribution")

                col1, col2, col3 = st.columns(3)

                col1.metric("😊 Positive", int(counts["Positive"]))
                col2.metric("☹️ Negative", int(counts["Negative"]))
                col3.metric("😐 Neutral", int(counts["Neutral"]))

                st.bar_chart(counts)

                csv_output = data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Analysis Results",
                    data=csv_output,
                    file_name="sentiment_results.csv",
                    mime="text/csv"
                )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")


# ABOUT PROJECT
elif page == "About Project":

    st.title("ℹ️ About Our Project")

    st.subheader("AI-Based Sentiment Analysis Tool")

    st.write("""
    The main objective of this project is to develop a simple
    application that identifies the sentiment expressed in
    textual information.

    The application uses Natural Language Processing and
    the VADER sentiment analyzer to classify text.
    """)

    st.subheader("Technologies Used")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Streamlit",
            "NLTK",
            "VADER",
            "Pandas"
        ],
        "Purpose": [
            "Programming language",
            "Web application interface",
            "Natural Language Processing",
            "Sentiment detection",
            "Data handling"
        ]
    })

    st.table(technologies)

    st.subheader("Project Limitations")

    st.write("""
    - May not correctly understand sarcasm.
    - Complex sentences can affect predictions.
    - Slang and spelling mistakes may affect results.
    - VADER is mainly designed for English text.
    """)

    st.info(
        "This project uses a lexicon-based, rule-based "
        "sentiment analysis method called VADER."
    )

st.divider()

st.caption(
    "AI-Based Sentiment Analysis Tool | "
    "Data Science Engineering Student Project"
)
