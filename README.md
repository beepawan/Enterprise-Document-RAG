# RAG PDF Chatbot

A simple web app that lets you talk to your PDFs using LangChain, FAISS, and the Gemini API.

## Features
- Extracts text from PDFs using PyPDF2
- Chunks text and creates vector embeddings using Google Generative AI
- Stores vectors in a local FAISS index
- Simple Streamlit UI for uploading files and querying

## Running the project

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Put in your Gemini API key in the sidebar, upload a PDF, and start asking questions!
