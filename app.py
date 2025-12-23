import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ------------------- تحميل الموارد -------------------
@st.cache_resource
def load_nltk_resources():
    nltk.download('stopwords', quiet=True)
    return set(stopwords.words('english')), PorterStemmer()

stop_words, ps = load_nltk_resources()

# ------------------- دالة التنظيف -------------------
def clean_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = re.split('\W+', text)
    text = [ps.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(text)

# ------------------- تحميل الموديل والـ Vectorizer -------------------
@st.cache_resource
def load_model_and_vectorizer():
    with open('spam_detector_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, tfidf_vect = load_model_and_vectorizer()

# ------------------- دالة التنبؤ -------------------
def predict_email(email_text):
    cleaned = clean_text(email_text)
    if not cleaned.strip():
        return "❌ Empty or Invalid Email", 0, "gray"
    vectorized = tfidf_vect.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    
    if prediction == 1:
        label = "🚨 SPAM / PHISHING 🚨"
        confidence = probability[1] * 100
        color = "red"
    else:
        label = "✅ HAM - Legitimate Email ✅"
        confidence = probability[0] * 100
        color = "green"
    
    return label, confidence, color

# ------------------- فصل الإيميلات من الملف -------------------
def split_emails(file_content):
    parts = re.split(r'════════════════════════════════════════════════════════════', file_content)
    emails = []
    current_email = ""
    current_title = "Untitled Email"
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "Email" in part and "-" in part:
            if current_email:
                emails.append((current_title, current_email.strip()))
            lines = part.splitlines()
            current_title = lines[0].strip() if lines else "Unknown"
            current_email = "\n".join(lines[1:]) if len(lines) > 1 else ""
        else:
            current_email += "\n" + part
    
    if current_email:
        emails.append((current_title, current_email.strip()))
    
    return emails

# ------------------- واجهة Streamlit -------------------
st.set_page_config(page_title="Email Spam & Phishing Detector", page_icon="📧", layout="centered")

st.title("📧 Email Spam & Phishing Detector")
st.markdown("### Detect spam/phishing from text or uploaded .txt files (single or multiple emails)")

tab1, tab2 = st.tabs(["📝 Type Email", "📂 Upload File"])

# تهيئة session_state لتخزين النتايج
if 'results_text' not in st.session_state:
    st.session_state.results_text = ""

with tab1:
    st.markdown("**Paste one email content:**")
    email_text = st.text_area("Email Text", height=250, placeholder="Paste one email here...", key="type_tab")

    if st.button("🔍 Detect from Text", type="primary", use_container_width=True):
        if not email_text.strip():
            st.warning("⚠️ Please enter email text.")
        else:
            with st.spinner("Analyzing..."):
                result, confidence, color = predict_email(email_text)
            st.markdown(f"## Result: <span style='color:{color}; font-size:36px;'>{result}</span>", unsafe_allow_html=True)
            st.markdown(f"### Confidence: **{confidence:.2f}%**")
            if "SPAM" in result:
                st.error("Warning: This email may be spam or phishing!")
            else:
                st.success("This email appears safe.")

            # حفظ النتيجة في session_state
            st.session_state.results_text = f"Single Email Analysis\n"
            st.session_state.results_text += f"{'='*50}\n"
            st.session_state.results_text += f"Result: {result}\n"
            st.session_state.results_text += f"Confidence: {confidence:.2f}%\n"
            st.session_state.results_text += f"{'='*50}\n\n"
            st.session_state.results_text += "Email Content:\n" + email_text

            st.download_button(
                label="📥 Download Result as TXT",
                data=st.session_state.results_text,
                file_name="single_email_result.txt",
                mime="text/plain",
                key="download_single"
            )

with tab2:
    st.markdown("**Upload a .txt file (supports one or multiple emails):**")
    uploaded_file = st.file_uploader("Choose a file", type=['txt'], key="file_uploader_unique")

    if uploaded_file is not None:
        try:
            bytes_data = uploaded_file.read()
            file_content = bytes_data.decode("utf-8", errors="ignore")
            
            preview = file_content[:600] + "..." if len(file_content) > 600 else file_content
            st.text_area("File Preview", value=preview, height=150, disabled=True, key="file_preview_unique")
            
            if st.button("🔍 Analyze All Emails in File", type="primary", use_container_width=True, key="analyze_button_unique"):
                with st.spinner("Splitting and analyzing emails..."):
                    emails = split_emails(file_content)
                
                if not emails:
                    st.warning("No emails detected. Use the separator lines for multiple emails.")
                else:
                    st.success(f"Found **{len(emails)}** email(s)!")
                    
                    # بناء النتايج
                    results_text = f"Analysis Results for: {uploaded_file.name}\n"
                    results_text += f"Total Emails Detected: {len(emails)}\n"
                    results_text += f"{'='*60}\n\n"

                    for i, (title, content) in enumerate(emails, 1):
                        with st.expander(f"📧 {title or f'Email {i}'}", expanded=False):
                            st.text_area(
                                "Content",
                                value=content[:500] + "..." if len(content) > 500 else content,
                                height=150,
                                disabled=True,
                                key=f"email_content_{i}_{uploaded_file.name}"
                            )
                            result, confidence, color = predict_email(content)
                            st.markdown(f"**Result:** <span style='color:{color}; font-size:28px;'>{result}</span>", unsafe_allow_html=True)
                            st.markdown(f"**Confidence:** {confidence:.2f}%")
                            if "SPAM" in result:
                                st.error("⚠️ Potential spam/phishing detected!")
                            else:
                                st.success("✅ Appears legitimate")

                            results_text += f"{title or f'Email {i}'}\n"
                            results_text += f"Result: {result}\n"
                            results_text += f"Confidence: {confidence:.2f}%\n"
                            results_text += f"{'-'*40}\n\n"

                    # حفظ في session_state وزر التحميل
                    st.session_state.results_text = results_text
                    st.download_button(
                        label="📥 Download All Results as TXT",
                        data=st.session_state.results_text,
                        file_name=f"detection_results_{uploaded_file.name}",
                        mime="text/plain",
                        key="download_all_results"
                    )

        except Exception as e:
            st.error(f"Error reading file: {e}")

st.markdown("---")
st.caption("Advanced Spam & Phishing Detector | Bulk Analysis + Results Export | Built with ❤️ using Streamlit")