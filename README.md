# 🎓 CampusGPT – AI-Powered Academic PDF Assistant

CampusGPT is an AI-powered academic assistant that allows students to upload academic PDF documents and ask questions about their content. It uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information and generate context-aware answers with source references.

🔗 **Live Demo:** https://campusgpt-sf8ignprawstygzsymmb7u.streamlit.app/

## 📸 Application Preview

![CampusGPT Dashboard](campusgpt-dashboard.png.png)

*AI-generated visual preview representing the CampusGPT interface.*

## 🚀 Features

- **Multiple PDF Upload:** Upload and process multiple academic PDF documents.
- **AI-Powered Question Answering:** Ask questions about uploaded documents using natural language.
- **RAG Pipeline:** Retrieves relevant document content before generating answers.
- **Hybrid Search:** Combines semantic vector search and keyword-based retrieval.
- **FAISS Vector Database:** Efficient similarity search over document embeddings.
- **Source References:** Displays source PDF names and page numbers.
- **Document Management:** Process and delete uploaded PDFs.
- **Chat History:** Create, rename, and manage conversations.
- **Local Data Persistence:** Stores document indexes and conversation data locally.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Web application interface |
| Google Gemini API | AI answer generation |
| Gemini Embeddings | Text embeddings |
| FAISS | Vector similarity search |
| PyPDF | PDF text extraction |
| NumPy | Numerical operations |
| JSON | Metadata and chat storage |

## 🏗️ Application Workflow

1. Upload academic PDF documents.
2. Extract text from PDF pages.
3. Split extracted text into smaller chunks.
4. Generate embeddings for the text chunks.
5. Store embeddings in a FAISS vector index.
6. Retrieve relevant chunks using hybrid search.
7. Send retrieved context to the Gemini API.
8. Generate answers with source document and page references.

## 📂 Project Structure

```text
CampusGPT/
│
├── app.py                 # Streamlit application
├── rag_pipeline.py        # RAG pipeline and retrieval logic
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── .gitignore             # Ignored files
│
├── storage/               # Runtime indexes and chat data
├── uploads/               # Uploaded PDF documents
└── venv/                  # Python virtual environment
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/MedipallySreeharsha/CampusGPT.git
```

### 2. Navigate to the project

```bash
cd CampusGPT
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your actual Gemini API key.

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 💡 Example Questions

- What is Artificial Intelligence?
- Explain supervised and unsupervised learning.
- What is a data structure?
- Explain binary search.
- Compare stack and queue.

Answers are generated using information retrieved from uploaded documents.

## 🌐 Deployment

CampusGPT is deployed using **Streamlit Community Cloud**.

**Live Application:**  
https://campusgpt-sf8ignprawstygzsymmb7u.streamlit.app/

## 🔐 Security and Limitations

- Store API keys securely using environment variables or Streamlit Secrets.
- Do not upload confidential academic or personal documents.
- Local storage is used for uploaded PDFs, indexes, and chat history.
- Streamlit Community Cloud local storage is ephemeral. Uploaded files, indexes, and chat history are not guaranteed to persist across restarts or redeployments.

## 👨‍💻 Author

**Sreeharsha Medipally**

- GitHub: https://github.com/MedipallySreeharsha
- Project: [CampusGPT](https://github.com/MedipallySreeharsha/CampusGPT)

---
