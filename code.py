import os
import time
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai.errors import ClientError, ServerError
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI PDF & Policy Assistant", page_icon="📄")
st.title("📄 AI-Powered PDF & Company Policy Assistant")
st.write("Upload a PDF or company policy document and ask questions about its content.")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY not found. Please add your key to the .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.8-flash"
EMBEDDING_MODEL = "gemini-embedding-001"


def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    all_text = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            all_text.append(f"[Page {idx}]\n{text}")
    return "\n\n".join(all_text)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += max(1, chunk_size - overlap)
    return chunks


def get_embeddings(texts: list[str]) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
    vectors = [item.values for item in response.embeddings]
    return np.array(vectors, dtype=np.float32)


def retrieve_top_chunks(query: str, chunks: list[str], chunk_embeddings: np.ndarray, top_k: int = 3) -> list[str]:
    q_emb = get_embeddings([query])[0]
    norms = np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_emb)
    norms = np.where(norms == 0, 1e-10, norms)
    scores = np.dot(chunk_embeddings, q_emb) / norms
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


def stream_with_resilience(prompt: str):
    for attempt in range(3):
        try:
            stream = client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=prompt,
            )
            has_any_text = False
            for chunk in stream:
                if chunk.text:
                    has_any_text = True
                    yield chunk.text
            if has_any_text:
                return
            yield "The document does not contain this information."
            return
        except ServerError:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
            else:
                yield (
                    "The model servers are experiencing high demand right now (`503 UNAVAILABLE`). "
                    "Please wait a few moments and try again."
                )
                return
        except ClientError as exc:
            if exc.code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
                yield (
                    "Daily free API quota has been reached (`429 RESOURCE_EXHAUSTED`). "
                    "Please try again after the quota resets or use an API key with available quota."
                )
                return
            yield f"Request error (`{exc.code}`): Please check your API configuration and try again."
            return


uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    file_key = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("current_file_key") != file_key:
        try:
            with st.spinner("Reading PDF and generating embeddings..."):
                raw_text = extract_text_from_pdf(uploaded_file)
                if not raw_text.strip():
                    st.warning("No readable text found in this PDF (it may be a scanned image PDF).")
                    st.stop()
                chunks = chunk_text(raw_text)
                embeddings = get_embeddings(chunks)
                st.session_state["current_file_key"] = file_key
                st.session_state["chunks"] = chunks
                st.session_state["embeddings"] = embeddings
                st.session_state["messages"] = []
            st.success(f"PDF is ready! Created {len(chunks)} chunks.")
        except ClientError as exc:
            if exc.code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
                st.warning(
                    "Daily free API quota has been reached (`429 RESOURCE_EXHAUSTED`). "
                    "Please try again after the quota resets."
                )
                st.stop()
            raise

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("Ask a question about the PDF...")

    if question and question.strip():
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                relevant_chunks = retrieve_top_chunks(
                    question,
                    st.session_state["chunks"],
                    st.session_state["embeddings"],
                    top_k=3,
                )
                context = "\n\n---\n\n".join(relevant_chunks)

                prompt = f"""
You are a helpful policy and document assistant.
Answer the question strictly based on the provided CONTEXT.
If the answer is not present in the context, clearly state that the document does not contain this information—do not guess or make things up.

CONTEXT:
{context}

QUESTION:
{question}
"""
                full_response = st.write_stream(stream_with_resilience(prompt))
            except ClientError as exc:
                if exc.code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
                    full_response = (
                        "Daily free API quota has been reached (`429 RESOURCE_EXHAUSTED`). "
                        "Please try again after the quota resets."
                    )
                    st.warning(full_response)
                else:
                    full_response = f"Request error (`{exc.code}`): Please try again."
                    st.error(full_response)

        st.session_state["messages"].append({"role": "assistant", "content": full_response})