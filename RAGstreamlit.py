import streamlit as st
import os
import logging
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
import ollama
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ChatGPT-style dark theme CSS
st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global dark theme */
    .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #343541;
        color: #ececf1;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Main content area */
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 768px;
        margin: 0 auto;
    }
    
    /* Header */
    .header-container {
        text-align: center;
        padding: 1rem 0 2rem 0;
        border-bottom: 1px solid #565869;
        margin-bottom: 1rem;
    }
    
    .app-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #ffffff;
        margin: 0;
    }
    
    /* Chat messages */
    .chat-container {
        min-height: 400px;
        max-height: 500px;
        overflow-y: auto;
        padding: 0;
        margin-bottom: 1rem;
    }
    
    /* User message - right aligned, darker */
    .user-message {
        background-color: #40414f;
        color: #ececf1;
        padding: 1rem 1.5rem;
        border-radius: 16px;
        margin: 0.75rem 0;
        margin-left: 20%;
        font-size: 0.95rem;
        line-height: 1.5;
        border: 1px solid #565869;
    }
    
    /* AI message - left aligned, ChatGPT style */
    .ai-message {
        background-color: #444654;
        color: #ececf1;
        padding: 1rem 1.5rem;
        border-radius: 16px;
        margin: 0.75rem 0;
        margin-right: 20%;
        font-size: 0.95rem;
        line-height: 1.6;
        border: 1px solid #565869;
        position: relative;
    }
    
    .ai-message:before {
        content: "🤖";
        position: absolute;
        left: -30px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 1.2rem;
    }
    
    /* Input styling - Dark with proper contrast */
    .stTextInput > div > div > input {
        background-color: #40414f !important;
        border: 1px solid #565869 !important;
        border-radius: 12px !important;
        padding: 1rem 1.5rem !important;
        font-size: 1rem !important;
        color: #ececf1 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #10a37f !important;
        box-shadow: 0 0 0 1px #10a37f !important;
        outline: none !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: #8e8ea0 !important;
        font-style: normal !important;
    }
    
    /* Text area styling */
    .stTextArea > div > div > textarea {
        background-color: #40414f !important;
        border: 1px solid #565869 !important;
        border-radius: 12px !important;
        padding: 1rem 1.5rem !important;
        font-size: 1rem !important;
        color: #ececf1 !important;
        font-family: 'Inter', sans-serif !important;
        resize: none !important;
        min-height: 120px !important;
    }
    
    .stTextArea > div > div > textarea:focus {
        border-color: #10a37f !important;
        box-shadow: 0 0 0 1px #10a37f !important;
        outline: none !important;
    }
    
    .stTextArea > div > div > textarea::placeholder {
        color: #8e8ea0 !important;
    }
    
    /* Button styling - ChatGPT green */
    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #10a37f !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
        width: 100% !important;
    }
    
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #0d8f6f !important;
    }
    
    .stButton > button:disabled,
    .stFormSubmitButton > button:disabled {
        background-color: #565869 !important;
        color: #8e8ea0 !important;
        cursor: not-allowed !important;
    }
    
    /* File uploader */
    .stFileUploader > div {
        background-color: #40414f !important;
        border: 2px dashed #565869 !important;
        border-radius: 12px !important;
        padding: 2rem !important;
        text-align: center !important;
    }
    
    .stFileUploader > div:hover {
        border-color: #10a37f !important;
    }
    
    .stFileUploader label {
        color: #ececf1 !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Loading spinner */
    .loading-container {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 2rem;
    }
    
    .loading-spinner {
        width: 20px;
        height: 20px;
        border: 2px solid #565869;
        border-top: 2px solid #10a37f;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Status messages */
    .stSuccess {
        background-color: rgba(16, 163, 127, 0.1) !important;
        border: 1px solid #10a37f !important;
        color: #10a37f !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    .stError {
        background-color: rgba(244, 67, 54, 0.1) !important;
        border: 1px solid #f44336 !important;
        color: #f44336 !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    .stWarning {
        background-color: rgba(255, 193, 7, 0.1) !important;
        border: 1px solid #ffc107 !important;
        color: #ffc107 !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Input container */
    .input-container {
        position: sticky;
        bottom: 0;
        background-color: #343541;
        padding: 1rem 0;
        border-top: 1px solid #565869;
        margin-top: 1rem;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
    }
    
    ::-webkit-scrollbar-track {
        background: #343541;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #565869;
        border-radius: 3px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #8e8ea0;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .user-message, .ai-message {
            margin-left: 0 !important;
            margin-right: 0 !important;
        }
        
        .ai-message:before {
            left: -25px;
        }
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6, p, span, div {
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Select box styling */
    .stSelectbox > div > div {
        background-color: #40414f !important;
        border: 1px solid #565869 !important;
        border-radius: 8px !important;
        color: #ececf1 !important;
    }
    
    /* Checkbox styling */
    .stCheckbox > label {
        color: #ececf1 !important;
        font-family: 'Inter', sans-serif !important;
    }
</style>
""", unsafe_allow_html=True)

class RAGAssistant:
    def __init__(self):
        self.doc_path = "./data/kanye.pdf"
        self.model_name = "llama3.2"
        self.embedding_model = "nomic-embed-text"
        self.vector_store = None
        self.retriever = None
        self.chain = None
        
    def load_document(self, file_path=None):
        """Load PDF document"""
        try:
            path = file_path or self.doc_path
            if os.path.exists(path):
                loader = UnstructuredPDFLoader(file_path=path)
                data = loader.load()
                return data
            else:
                st.error("📄 PDF file not found")
                return None
        except Exception as e:
            st.error(f"❌ Error loading document: {str(e)}")
            return None
    
    def split_documents(self, documents):
        """Split documents into chunks"""
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1200, 
                chunk_overlap=300
            )
            chunks = text_splitter.split_documents(documents)
            return chunks
        except Exception as e:
            st.error(f"❌ Error splitting documents: {str(e)}")
            return None
    
    def create_vector_store(self, chunks):
        """Create vector store from document chunks"""
        try:
            # Pull embedding model if not available
            try:
                ollama.pull(self.embedding_model)
            except:
                pass
            
            vector_db = Chroma.from_documents(
                documents=chunks,
                embedding=OllamaEmbeddings(model=self.embedding_model),
                collection_name="rag_collection"
            )
            return vector_db
        except Exception as e:
            st.error(f"❌ Error creating vector store: {str(e)}")
            return None
    
    def setup_retriever(self, vector_store):
        """Setup retriever with multi-query"""
        try:
            llm = ChatOllama(model=self.model_name)
            
            query_prompt = PromptTemplate(
                input_variables=["question"],
                template="""You are an AI assistant. Generate 3 different versions of the given question to retrieve relevant documents. Provide these alternative questions separated by newlines.
                Original question: {question}"""
            )
            
            retriever = MultiQueryRetriever.from_llm(
                vector_store.as_retriever(),
                llm,
                prompt=query_prompt
            )
            return retriever
        except Exception as e:
            st.error(f"❌ Error setting up retriever: {str(e)}")
            return None
    
    def create_rag_chain(self, retriever):
        """Create RAG chain"""
        try:
            llm = ChatOllama(model=self.model_name)
            
            template = """Answer the question based on the following context:
            {context}
            
            Question: {question}
            
            Answer:"""
            
            prompt = ChatPromptTemplate.from_template(template)
            
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            return chain
        except Exception as e:
            st.error(f"❌ Error creating RAG chain: {str(e)}")
            return None
    
    def initialize_rag(self):
        """Initialize the complete RAG system"""
        if self.chain is not None:
            return True
            
        with st.spinner("🔄 Initializing AI Assistant..."):
            # Load document
            documents = self.load_document()
            if not documents:
                return False
            
            # Split documents
            chunks = self.split_documents(documents)
            if not chunks:
                return False
            
            # Create vector store
            self.vector_store = self.create_vector_store(chunks)
            if not self.vector_store:
                return False
            
            # Setup retriever
            self.retriever = self.setup_retriever(self.vector_store)
            if not self.retriever:
                return False
            
            # Create RAG chain
            self.chain = self.create_rag_chain(self.retriever)
            if not self.chain:
                return False
            
            return True
    
    def ask_question(self, question):
        """Ask a question to the RAG system"""
        try:
            if not self.chain:
                if not self.initialize_rag():
                    return "❌ Failed to initialize AI system"
            
            response = self.chain.invoke(question)
            return response
        except Exception as e:
            return f"❌ Error: {str(e)}"

def main():
    # Header
    st.markdown("""
    <div class="header-container">
        <h1 class="app-title">AI Document Assistant</h1>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize RAG assistant
    if 'rag_assistant' not in st.session_state:
        st.session_state.rag_assistant = RAGAssistant()
    
    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="ai-message">
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
        
        # Welcome message
        if not st.session_state.messages:
            st.markdown("""
            <div class="ai-message">
                👋 Hello! I'm your AI Document Assistant. I can help you ask questions about the loaded PDF document. What would you like to know?
            </div>
            """, unsafe_allow_html=True)
    
    # Input container
    st.markdown('<div class="input-container">', unsafe_allow_html=True)
    
    # Use a form to handle input properly
    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        
        with col1:
            question = st.text_input(
                "Ask a question",
                placeholder="Ask me anything about the document...",
                label_visibility="collapsed"
            )
        
        with col2:
            send_button = st.form_submit_button("Send")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Handle user input
    if send_button and question:
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": question})
        
        # Get AI response
        with st.spinner("🤔 Thinking..."):
            response = st.session_state.rag_assistant.ask_question(question)
        
        # Add AI response to chat
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Rerun to update the chat
        st.rerun()
    
    # Sidebar with options
    with st.sidebar:
        st.markdown("### 🛠️ Options")
        
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("### 📊 Status")
        if hasattr(st.session_state.rag_assistant, 'chain') and st.session_state.rag_assistant.chain:
            st.success("✅ AI Ready")
        else:
            st.warning("⚠️ AI Initializing...")
        
        st.markdown("### 📝 Instructions")
        st.info("""
        1. The AI is loaded with a PDF document
        2. Ask questions about the content
        3. Get intelligent responses based on the document
        4. Use the clear button to start fresh
        """)

if __name__ == "__main__":
    main()
