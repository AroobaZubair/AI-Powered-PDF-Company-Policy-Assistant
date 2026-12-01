# PROJECT REPORT: AI-POWERED PDF & COMPANY POLICY ASSISTANT

## 1. Project Overview (What Was Built)
This project is an interactive **AI-Powered PDF & Company Policy Assistant** built using **Python**, **Streamlit**, **Google Gemini**, and a **Retrieval-Augmented Generation (RAG)** pipeline. Users can upload a PDF document (such as a company HR handbook or policy guide), ask questions in a chat interface, and receive live streamed answers based strictly on the uploaded document.

## 2. Problem Statement & Motivation (Why Was It Built)
Standard AI models can sometimes guess or make up answers when exact facts are missing from context—which creates risk for company policies, rules, and official documents. This project was built to address three core issues:
* **Preventing Hallucinations:** Answers stay grounded in retrieved document sections, and the assistant explicitly states when information is missing instead of guessing.
* **Interactive & Smooth Experience:** A chat interface (`st.chat_message`, `st.chat_input`) with real-time response streaming (`st.write_stream`) makes reading answers natural and fast.
* **API Error Resilience:** Temporary server load (`503 UNAVAILABLE`) uses retry handling, and free-tier quota limits (`429 RESOURCE_EXHAUSTED`) show clear warning messages instead of raw error tracebacks.

## 3. Objective & Purpose (What Is It Made For)
* Helping users quickly find specific rules, guidelines, and policy answers inside long PDF files without reading every page manually.
* Demonstrating a clear, document-grounded RAG pipeline with chat history, live streaming, and practical error handling for portfolio and technical showcase use.
* Providing predictable, user-friendly messages when a policy is missing from the PDF or when API quota/server limits occur.

## 4. Application Scope (Where Can It Be Used)
* **Organizations & HR Teams:** Quick lookup for employee handbooks, leave policies, dress codes, allowances, and workplace rules.
* **Students, Analysts & Researchers:** Querying reference PDFs, reports, or structured study and policy documents.
* **Portfolio & Technical Demos:** Showcasing PDF text extraction, chunking, embeddings and similarity retrieval, streaming chat UI, and error resilience.

## 5. Target Users (Who Can Use It)
* **Employees & Job Seekers:** Anyone checking company rules, benefits, or onboarding guidelines.
* **HR & Operations Staff:** Anyone needing fast, document-backed answers from policy files.
* **Developers, Reviewers & Recruiters:** Anyone testing or running the application locally or via Streamlit Community Cloud with a valid `GEMINI_API_KEY`.

## 6. System Architecture & Methodology
1. **PDF Text Extraction:** Reads uploaded PDF files page-by-page using `pypdf` and adds page markers (`[Page 1]`, `[Page 2]`, etc.).
2. **Text Chunking:** Splits extracted text into overlapping chunks so sentences and rules keep their context.
3. **Embeddings & Retrieval:** Generates embeddings for chunks and user queries using `gemini-embedding-001` and selects the top matching chunks using cosine similarity via `NumPy`.
4. **Grounded Generation & Streaming:** Passes only the top retrieved chunks as context to `gemini-3.8-flash`, streams responses into the chat window, and states clearly when information is absent from the document.
5. **Error Handling:** Retries transient `503` server errors and displays clean warning messages when `429` quota limits are reached.

## 7. Technology Stack
* **Language:** Python
* **Web & Chat UI:** Streamlit
* **Models & SDK:** Google GenAI SDK (`gemini-3.8-flash`, `gemini-embedding-001`)
* **PDF & Numerical Processing:** `pypdf`, `NumPy`
* **Configuration:** `python-dotenv`

## 8. Setup & Local Execution Guide
1. Clone or download the repository and open the project folder:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>



1. Install the required dependencies:
pip install -r requirements.txt


2. Create a .env file in the project root and add your API key (do not commit .env to GitHub):
GEMINI_API_KEY=your_api_key_here


3. Run the Streamlit application:
streamlit run code.py
