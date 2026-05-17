import os
from dotenv import load_dotenv
import streamlit as st
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
# NEW IMPORT: For managing conversational memory buffer lengths
from llama_index.core.memory import ChatMemoryBuffer

# 1. Load API keys from your secured environment
load_dotenv()

# Set up clean, professional page configurations for Streamlit
st.set_page_config(page_title="PolicyLens AI", layout="centered")
st.title("PolicyLens: AI Policy Advisor (With Memory)")
st.markdown("---")

# 2. Cache the resource connections so your app stays fast on every rerun
@st.cache_resource
def initialize_rag_pipeline():
    # Load embedding model (Perfectly matches ingest.py)
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    
    # Initialize the Groq LLM (Using the current active production model)
    llm = Groq(model="llama-3.1-8b-instant")
    
    # Connect to Pinecone Index
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    pinecone_index = pc.Index("policy-lens")
    
    # Link Pinecone to LlamaIndex
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    
    # Assemble the read-only query index
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store, 
        embed_model=embed_model
    )
    
    # NEW ADDITION: Defining a strict System Prompt persona
    system_prompt = (
        "You are 'PolicyLens', an elite, objective AI government policy analyst. "
        "Your task is to answer user queries using ONLY the provided policy context from Pinecone.\n"
        "Rules:\n"
        "1. Be direct, professional, and point out specific page numbers if available in the context.\n"
        "2. If the answer cannot be found in the context, say 'I cannot find that specific information "
        "in the policy document.' Do not invent facts outside the text."
    )
    
    # NEW ADDITION: Initialize Chat Memory (Keeps track of the last ~3000 tokens of chat)
    memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
    
    # UPGRADE: Changed from .as_query_engine() to .as_chat_engine()
    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context", # Rewrites questions using history, then fetches context
        llm=llm,
        memory=memory,
        system_prompt=system_prompt,
        similarity_top_k=3
    )
    return chat_engine

# Try-Except block ensures your app prints an easy-to-read error if API keys are missing
try:
    chat_engine = initialize_rag_pipeline()
    
    # 3. Streamlit Chat Interface UI
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display your historical chat messages nicely on the UI
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Wait for the user to type a question
    if user_query := st.chat_input("Ask a question about the National AI Policy..."):
        # Display the user's question instantly
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        # Generate the AI response using our Pinecone background context
        with st.chat_message("assistant"):
            with st.spinner("Searching policy database & thinking..."):
                # UPGRADE: Calling .chat() instead of .query() handles the memory workflow
                response = chat_engine.chat(user_query)
                st.markdown(response.response)
        
        st.session_state.messages.append({"role": "assistant", "content": response.response})

except Exception as e:
    st.error(f"Initialization Error: Details: {e}")
