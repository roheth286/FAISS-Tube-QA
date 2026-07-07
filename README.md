# FAISS-Tube QA

A Retrieval-Augmented Generation (RAG) application that fetches YouTube video transcripts, generates concise summaries, and answers questions about the video content with high precision.

![Application Preview](assets/output.png)

---

## 🚀 Key Features
- **Automatic Transcript Extraction**: Fetches English transcripts directly from YouTube videos using the video URL.
- **Context-Aware Summarization**: Summarizes long video transcripts into structured, concise summaries using Google Gemini.
- **Semantic Question Answering (RAG)**: Indexes transcripts into a vector database to search and retrieve relevant contexts, answering user queries based *only* on the video content.
- **Interactive UI**: A beautiful dark-themed Gradio web interface.

---

## 🛠️ Technology Stack & Frameworks
This project relies on several modern frameworks and libraries:
1. **LangChain**: Orchestrates the RAG workflow, linking prompt templates, document embedding, indexing, and LLMs.
2. **FAISS (Facebook AI Similarity Search)**: Acts as our local vector database for fast, similarity-based context retrieval.
3. **HuggingFace Embeddings**: Uses the `sentence-transformers/all-MiniLM-L6-v2` model to generate semantic vectors of chunked transcript texts.
4. **Google Gemini LLM**: Utilizes `gemini-2.5-flash` via `langchain-google-genai` to generate summaries and precise answers.
5. **YouTube Transcript API**: Downloads raw subtitle data for processing.
6. **Gradio**: Builds the interactive, responsive user interface.

---

## ⚙️ Setup & Installation

### 1. Activate the Virtual Environment
Open PowerShell or your preferred terminal in the project directory:
```powershell
.\.venv\Scripts\activate
```

### 2. Install Dependencies
Install all required packages from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### 3. Environment Variables
Create or edit your `.env` file in the root directory and add your Google Gemini API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## 🏃 How to Run the Project
You can launch the web interface in one of two ways:

* **Modular Version (Recommended)**: Runs the project using modular structure from the `src/` directory.
  ```powershell
  python main.py
  ```
* **Single-File Version**: Runs the self-contained script containing all logic.
  ```powershell
  python ytbot.py
  ```

Once started, open your browser and navigate to:
```url
http://127.0.0.1:7860
```

---

## 📖 Steps to Generate the Summary
Follow these steps to summarize a video:

1. **Input the video URL**: Enter the following URL into the input field labeled "YouTube Video URL":
   `https://www.youtube.com/watch?v=T-D1OfcDW1M`
2. **Summarize the video**: Click the **Summarize Video** button. The application will fetch the transcript and generate a summary based on the content of the video.
3. **View the summary**: Once the summarization is complete, the generated summary will be displayed in the **Video Summary** text box.
