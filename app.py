import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import TextVectorization
from sentence_transformers import SentenceTransformer, util

@st.cache_resource
def load_all_models():
    print("⚙️ Loading all models...")

    # 1️⃣ Load classifier model
    model = load_model("models/model.h5")

    # 2️⃣ Load label vocab (for decoding predictions)
    with open("models/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    # 3️⃣ Load TextVectorization config + word vocabulary
    with open("models/text_vectorizer_config.pkl", "rb") as f:
        text_vec_config = pickle.load(f)
    with open("models/text_vectorizer_vocab.pkl", "rb") as f:
        word_vocab = pickle.load(f)

    # --- Ensure vocabulary size matches max_tokens from config ---
    max_tokens = text_vec_config.get("max_tokens", None)
    if max_tokens is not None and len(word_vocab) > max_tokens:
        print(f"⚠️ word_vocab ({len(word_vocab)}) > max_tokens ({max_tokens}) — trimming to match.")
        word_vocab = word_vocab[:max_tokens]
    else:
        print(f"✅ word_vocab length OK: {len(word_vocab)} <= max_tokens ({max_tokens})")

    # Rebuild TextVectorization layer — force it to use 'count' mode to avoid IDF errors
    text_vec_config["output_mode"] = "count"
    text_vectorizer = TextVectorization.from_config(text_vec_config)
    
    # 4️⃣ Load vocabulary (ignore TF-IDF weights)
    with open("models/text_vectorizer_weights.pkl", "rb") as f:
        weights = pickle.load(f)

    text_vectorizer.set_vocabulary(word_vocab)

    # 5️⃣ Load embeddings + sentences
    with open("models/embeddings.pkl", "rb") as f:
        embeddings = pickle.load(f)
    with open("models/sentences.pkl", "rb") as f:
        sentences = pickle.load(f)

    # 6️⃣ SentenceTransformer for recommendations
    rec_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("✅ All models and vectorizer loaded successfully.")
    return model, vocab, text_vectorizer, embeddings, sentences, rec_model


# =====================================================
# 🧠 Helper functions
# =====================================================
def invert_multi_hot(encoded_labels, vocab):
    """Convert model output back into label names."""
    return [vocab[i] for i, val in enumerate(encoded_labels) if val == 1]


def predict_category(text, model, text_vectorizer, vocab):
    """Vectorize input text and predict subject area(s)."""
    vectorized_text = text_vectorizer([text])
    prediction = model.predict(vectorized_text)
    prediction = np.where(prediction > 0.5, 1, 0)
    predicted_labels = invert_multi_hot(prediction[0], vocab)
    return predicted_labels


# =====================================================
# 🖥️ Streamlit UI
# =====================================================
st.set_page_config(page_title="Research Paper Recommendation", page_icon="📚", layout="wide")

st.markdown(
    """
    <div style="text-align:center; padding: 2rem; background: linear-gradient(135deg, #0072ff, #00c6ff); color: white; border-radius: 15px;">
        <h1>📚 Research Paper Recommendation & Subject Area Prediction</h1>
        <p>AI system that predicts your research domain and recommends similar academic papers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# Load everything once (cached)
with st.spinner("⚙️ Loading models... Please wait."):
    model, vocab, text_vectorizer, embeddings, sentences, rec_model = load_all_models()
st.success("✅ All models loaded successfully — TF-IDF mode active!")

# =====================================================
# ✍️ User Input Section
# =====================================================
paper_title = st.text_input("📝 Enter your research paper title:")
paper_abstract = st.text_area("📄 Enter your research paper abstract or summary:", height=200)

# =====================================================
# 🔍 Prediction and Recommendation
# =====================================================
if st.button("🔍 Predict & Recommend"):
    if paper_title.strip() == "" or paper_abstract.strip() == "":
        st.warning("Please enter both the paper title and abstract.")
    else:
        with st.spinner("Analyzing and generating recommendations..."):
            # Combine title + abstract for richer context
            full_text = paper_title + " " + paper_abstract

            # Predict research domain
            predicted_labels = predict_category(full_text, model, text_vectorizer, vocab)
            st.subheader("🧭 Predicted Subject Areas:")
            st.success(", ".join(predicted_labels) if predicted_labels else "No confident predictions found.")

            # Generate recommendations
            query_embedding = rec_model.encode(full_text, convert_to_tensor=True)

            # Convert pre-saved numpy embeddings to torch tensor on same device
            import torch
            embeddings_tensor = torch.tensor(embeddings, device=query_embedding.device, dtype=torch.float32)

            cosine_scores = util.pytorch_cos_sim(query_embedding, embeddings_tensor)[0]
            top_results = torch.topk(cosine_scores, 5).indices.tolist()


            st.subheader("📄 Recommended Research Papers:")
            for idx in top_results:
                st.markdown(f"- {sentences[idx]}")

# =====================================================
# 🔚 Footer
# =====================================================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>Built by <b>Arjav Jain</b> ⚡ | Powered by TensorFlow & SentenceTransformers</p>",
    unsafe_allow_html=True,
)
