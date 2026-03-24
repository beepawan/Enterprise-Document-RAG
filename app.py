import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from PyPDF2 import PdfReader
import os

st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("PDF Chatbot Engine (RAG)")
st.markdown("Upload any PDF and ask questions about it.")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks, api_key):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template = """
    Read the context below and answer the question based on it.
    If the answer isn't in the context, just say you don't know based on the document.
    
    Context:\n {context}?\n
    Question: \n{question}\n
    
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

def user_input(user_question, api_key):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    st.write("---")
    st.write("**Answer:**")
    st.write(response["output_text"])

with st.sidebar:
    st.title("Config")
    api_key = st.text_input("Gemini API Key:", type="password")
    pdf_docs = st.file_uploader("Upload PDFs", accept_multiple_files=True)
    if st.button("Process Docs"):
        if api_key and pdf_docs:
            with st.spinner("Processing..."):
                os.environ["GOOGLE_API_KEY"] = api_key
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks, api_key)
                st.success("Done building index!")
        else:
            st.error("Missing key or docs")

user_question = st.text_input("Ask a question:")
if user_question and "GOOGLE_API_KEY" in os.environ:
    user_input(user_question, os.environ["GOOGLE_API_KEY"])
