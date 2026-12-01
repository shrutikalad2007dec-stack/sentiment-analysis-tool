import streamlit as st
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(
    page_title="AI-Based Sentiment Analysis Tool",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def load_analyzer():
    """Load VADER and download its lexicon if it is not already available."""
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

st.title("💬 AI-Based Sentiment Analysis Tool")
st.write(
    "Enter a sentence or review to identify whether its sentiment is "
    "Positive, Negative, or Neutral."
)

st.subheader("Analyze a single text")
user_text = st.text_area(
    "Enter your text here:",
    placeholder="Example: The service was excellent and the staff was helpful."
)

if st.button("Analyze Sentiment", type="primary"):
    if user_text.strip():
        label, compound, scores = analyze_sentiment(user_text)
        st.subheader("Analysis Result")

        if label == "Positive":
            st.success(f"Sentiment: {label} 😊")
        elif label == "Negative":
            st.error(f"Sentiment: {label} ☹️")
        else:
            st.info(f"Sentiment: {label} 😐")

        st.metric("Compound Score", f"{compound:.3f}")
        st.caption(
            "VADER compound scores range from -1 (most negative) "
            "to +1 (most positive)."
        )

        with st.expander("View detailed scores"):
            st.write(f"Positive score: {scores['pos']:.3f}")
            st.write(f"Neutral score: {scores['neu']:.3f}")
            st.write(f"Negative score: {scores['neg']:.3f}")
    else:
        st.warning("Please enter some text before clicking Analyze Sentiment.")

st.divider()
st.subheader("Analyze multiple reviews using a CSV file")
st.write("Upload a CSV file containing a column named `text`.")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if "text" not in data.columns:
            st.error("Your CSV file must contain a column named 'text'.")
        elif data.empty:
            st.warning("The uploaded CSV file is empty.")
        else:
            data["text"] = data["text"].fillna("").astype(str)
            results = data["text"].apply(analyze_sentiment)
            data["sentiment"] = results.apply(lambda item: item[0])
            data["compound_score"] = results.apply(lambda item: item[1])

            st.success("Analysis completed.")
            st.dataframe(data, use_container_width=True)

            counts = data["sentiment"].value_counts()
            st.subheader("Sentiment Distribution")
            st.bar_chart(counts)

            csv_output = data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv_output,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )
    except Exception as error:
        st.error(f"Unable to read this file. Please check the CSV format. Details: {error}")

st.divider()
st.caption(
    "Note: This tool uses the VADER lexicon and rule-based sentiment analyzer. "
    "Results are estimates and may not correctly understand sarcasm, context, "
    "or every language."
)
