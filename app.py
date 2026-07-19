import os
import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from pdf_reader import extract_text
from ml_analysis import (
    get_statistics,
    get_top_words,
    extract_keywords,
)

from dashboard import show_dashboard
from chatbot import ask_pdf
from predict import predict_category


# ==========================================
# PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# ==========================================
st.set_page_config(
    page_title="AI PDF Dashboard Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# SESSION STATE
# ==========================================
defaults = {
    "uploaded": False,
    "pdf_text": "",
    "total_pages": 0,
    "file_name": "",
    "pdf_details": [],
    "chat_history": [],
    "summary": "",
    "keywords": [],
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# PREMIUM AI CSS
# ==========================================
st.markdown("""
<style>

/* ==========================================
   MAIN APP
========================================== */

.stApp{
    background: linear-gradient(135deg,#0F172A,#1E293B);
    color:#F8FAFC;
}

/* ==========================================
   SIDEBAR
========================================== */

section[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#111827,#1F2937);
    border-right:2px solid #3B82F6;
}

/* ==========================================
   TITLES
========================================== */

h1{
    color:#FFFFFF;
    text-align:center;
    font-size:52px;
    font-weight:800;
}

h2{
    color:#60A5FA;
    font-weight:700;
}

h3{
    color:#A78BFA;
    font-weight:600;
}

p, label, span{
    color:#E5E7EB;
}

/* ==========================================
   BUTTONS
========================================== */

.stButton>button{

    width:100%;
    height:48px;

    background:linear-gradient(90deg,#2563EB,#7C3AED);

    color:white;

    border:none;

    border-radius:12px;

    font-weight:bold;

    transition:0.3s;

    box-shadow:0 4px 15px rgba(59,130,246,.35);

}

.stButton>button:hover{

    background:linear-gradient(90deg,#1D4ED8,#6D28D9);

    transform:translateY(-2px);

    box-shadow:0 8px 25px rgba(59,130,246,.45);

}

/* ==========================================
   METRIC CARDS
========================================== */

div[data-testid="metric-container"]{

    background:#273549;

    border:2px solid #3B82F6;

    border-radius:18px;

    padding:18px;

    box-shadow:0 8px 18px rgba(0,0,0,.35);

}

/* Metric Label */

div[data-testid="stMetricLabel"]{

    color:#CBD5E1 !important;

    font-size:17px !important;

    font-weight:600;

}

/* Metric Value */

div[data-testid="stMetricValue"]{

    color:#FFFFFF !important;

    font-size:42px !important;

    font-weight:800 !important;

}

/* Metric Delta */

div[data-testid="stMetricDelta"]{

    color:#22C55E !important;

}

/* ==========================================
   DATAFRAME
========================================== */

div[data-testid="stDataFrame"]{

    border-radius:15px;

    border:1px solid #3B82F6;

}

/* ==========================================
   FILE UPLOADER
========================================== */

section[data-testid="stFileUploader"]{

    background:#1E293B;

    border:2px dashed #60A5FA;

    border-radius:15px;

    padding:15px;

}

/* ==========================================
   CHAT
========================================== */

div[data-testid="stChatMessage"]{

    background:#273549;

    border-radius:15px;

    padding:10px;

}

/* ==========================================
   TABS
========================================== */

button[data-baseweb="tab"]{

    background:#273549;

    color:white;

    border-radius:10px;

    margin-right:5px;

}

button[data-baseweb="tab"][aria-selected="true"]{

    background:linear-gradient(90deg,#2563EB,#7C3AED);

    color:white;

}

/* ==========================================
   ALERTS
========================================== */

div[data-testid="stAlert"]{

    border-radius:12px;

}

/* ==========================================
   INPUT BOXES
========================================== */

.stTextInput input{

    background:#273549;

    color:white;

    border-radius:10px;

}

textarea{

    background:#273549 !important;

    color:white !important;

}

/* ==========================================
   SCROLLBAR
========================================== */

::-webkit-scrollbar{

    width:10px;

}

::-webkit-scrollbar-track{

    background:#111827;

}

::-webkit-scrollbar-thumb{

    background:#3B82F6;

    border-radius:10px;

}

/* ==========================================
   FOOTER
========================================== */

.footer{

    text-align:center;

    color:#CBD5E1;

    font-size:15px;

    margin-top:30px;

}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:

    st.title("🤖 AI PDF")

    if os.path.exists("assets/logo.png"):
        st.image("assets/logo.png", use_container_width=True)

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Chat Assistant",
            "Analytics",
            "Settings"
        ]
    )

    st.markdown("---")

    st.info("""
Upload a PDF document.

The AI will:

• Extract text

• Analyze content

• Generate dashboard

• Answer questions
""")


# ==========================================
# MAIN TITLE
# ==========================================
st.title("📄 AI PDF Dashboard Assistant")

st.write(
    "Upload a PDF document and let AI analyze the content."
)

st.divider()

enable_ocr = st.checkbox(
    "Enable OCR for Scanned PDFs",
    value=False
)

uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    pdf_details = []
    combined_text = ""
    total_pages = 0

    for pdf in uploaded_files:

        # Extract text from PDF
        text, pages = extract_text(pdf)

        # ML Prediction
        category, confidence = predict_category(text)

        st.subheader(f"📄 {pdf.name}")
        st.success(f"Predicted Category: {category}")
        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

        pdf_details.append({
            "File Name": pdf.name,
            "Pages": pages,
            "Words": len(text.split()),
            "Characters": len(text),
            "Category": category,
            "Confidence": round(confidence * 100, 2),
            "Text": text
        })

        combined_text += text + "\n"
        total_pages += pages

    st.session_state.uploaded = True
    st.session_state.pdf_details = pdf_details
    st.session_state.pdf_text = combined_text
    st.session_state.total_pages = total_pages
    st.session_state.file_name = f"{len(uploaded_files)} PDFs"

    st.success(f"✅ {len(uploaded_files)} PDFs Uploaded Successfully")

else:
    st.session_state.uploaded = False


#PDF Comparison

if st.session_state.uploaded:

    st.subheader("📄 PDF Comparison")

    comparison_df = pd.DataFrame(
        st.session_state.pdf_details
    )

    st.dataframe(
        comparison_df[
            [
                "File Name",
                "Pages",
                "Words",
                "Characters"
            ]
        ],
        use_container_width=True
    )


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if len(st.session_state.pdf_details) > 1:

    texts = [
        pdf["Text"]
        for pdf in st.session_state.pdf_details
    ]

    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf = vectorizer.fit_transform(texts)

    similarity = cosine_similarity(tfidf)

    similarity_df = pd.DataFrame(
        similarity,
        index=[
            pdf["File Name"]
            for pdf in st.session_state.pdf_details
        ],
        columns=[
            pdf["File Name"]
            for pdf in st.session_state.pdf_details
        ]
    )

    st.subheader("📊 PDF Similarity Matrix")

    st.dataframe(similarity_df.style.format("{:.2%}"))   


# ==========================================
# DASHBOARD
# ==========================================
if st.session_state.uploaded:

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"📄 File : {st.session_state.file_name}")

    with col2:
        st.info(f"📚 Pages : {st.session_state.total_pages}")

    stats = get_statistics(st.session_state.pdf_text)

    top_words = get_top_words(
        st.session_state.pdf_text
    )

    keywords = extract_keywords(
        st.session_state.pdf_text
    )

    st.session_state.keywords = keywords

    show_dashboard(
        text=st.session_state.pdf_text,
        top_words=top_words,
        keywords=keywords
    )

else:
    st.warning("Please upload a PDF file.")



# ==========================================
# PART 2
# AI CHAT + SUMMARY + KEYWORDS
# ==========================================

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🤖 AI Chat",
    "📝 AI Summary",
    "🔑 Keywords"
])

# ======================================================
# AI CHAT
# ======================================================

with tab1:

    st.subheader("🤖 AI Chat Assistant")
    st.write("Ask anything about the uploaded PDF.")

    if not st.session_state.uploaded:
        st.warning("Please upload a PDF first.")

    else:

        question = st.chat_input("Type your question...")

        if question:

            st.session_state.chat_history.append(
                ("You", question)
            )

            with st.spinner("Thinking..."):

                answer = ask_pdf(
                    question,
                    st.session_state.pdf_text
                )

            st.session_state.chat_history.append(
                ("AI", answer)
            )

        for sender, message in st.session_state.chat_history:

            with st.chat_message(
                "user" if sender == "You" else "assistant"
            ):
                st.write(message)


# ======================================================
# AI SUMMARY
# ======================================================

with tab2:

    st.subheader("📝 PDF Summary")

    if not st.session_state.uploaded:

        st.warning("Please upload a PDF first.")

    else:

        if st.button("Generate Summary"):

            with st.spinner("Generating Summary..."):

                summary_prompt = """
Summarize the uploaded PDF in bullet points.

Include:
1. Main topic
2. Key points
3. Conclusion

Keep the summary concise.
"""

                summary = ask_pdf(
                    summary_prompt,
                    st.session_state.pdf_text
                )

                st.session_state.summary = summary

        if st.session_state.summary:
            st.success(st.session_state.summary)


# ======================================================
# KEYWORDS
# ======================================================

with tab3:

    st.subheader("🔑 Important Keywords")

    if not st.session_state.uploaded:

        st.warning("Please upload a PDF first.")

    else:

        keyword_list = extract_keywords(
            st.session_state.pdf_text,
            top_n=15
        )

        if keyword_list:

            keyword_df = pd.DataFrame(
                keyword_list,
                columns=["Keyword", "Score"]
            )

            st.dataframe(
                keyword_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("📈 Top Frequent Words")

        frequent_words = get_top_words(
            st.session_state.pdf_text,
            top_n=15
        )

        if frequent_words:

            freq_df = pd.DataFrame(
                frequent_words,
                columns=["Word", "Count"]
            )

            fig = px.bar(
                freq_df,
                x="Word",
                y="Count",
                color="Count",
                text="Count",
                title="Top 15 Frequent Words"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ======================================================
# PART 3
# WORD CLOUD + SETTINGS + DOWNLOADS + FOOTER
# ======================================================

# ---------- Word Cloud Function ----------
def generate_wordcloud(text):
    if not text.strip():
        st.warning("No text available to generate Word Cloud.")
        return

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        colormap="viridis"
    ).generate(text)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")

    st.pyplot(fig)


# ======================================================
# WORD CLOUD
# ======================================================

st.divider()
st.header("☁️ Word Cloud")

if st.session_state.uploaded:
    generate_wordcloud(st.session_state.pdf_text)
else:
    st.info("Upload a PDF to generate the Word Cloud.")


# ======================================================
# SETTINGS
# ======================================================

st.sidebar.divider()
st.sidebar.header("⚙️ Settings")

theme = st.sidebar.selectbox(
    "Theme",
    ["Dark", "Light", "Blue", "Green"]
)

font_size = st.sidebar.slider(
    "Font Size",
    min_value=12,
    max_value=30,
    value=18
)

chat_temperature = st.sidebar.slider(
    "AI Creativity",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.1
)

st.sidebar.success("✅ Settings Saved")


# ======================================================
# DOWNLOADS
# ======================================================

st.divider()
st.header("⬇️ Downloads")

if st.session_state.uploaded:

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="📄 Download Extracted Text",
            data=st.session_state.pdf_text,
            file_name="Extracted_Text.txt",
            mime="text/plain"
        )

    with col2:

        report = f"""
AI PDF Dashboard Report

----------------------------------------

File Name : {st.session_state.file_name}

Pages : {st.session_state.total_pages}

Words : {len(st.session_state.pdf_text.split())}

Characters : {len(st.session_state.pdf_text)}

----------------------------------------
Generated using AI PDF Dashboard Assistant
"""

        st.download_button(
            label="📊 Download Report",
            data=report,
            file_name="PDF_Report.txt",
            mime="text/plain"
        )

else:
    st.info("Upload a PDF to enable downloads.")


# ======================================================
# FOOTER
# ======================================================

st.divider()

st.markdown(
    """
    <div style='text-align:center;
                color:gray;
                padding:20px;
                font-size:15px;'>

    ❤️ Made with Streamlit | NLP | Machine Learning | Generative AI

    </div>
    """,
    unsafe_allow_html=True
)


