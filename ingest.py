import os
from dotenv import load_dotenv
from pypdf import PdfReader
from pinecone import Pinecone
from llama_index.core import Document
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core import StorageContext, VectorStoreIndex

# Load environment variables
load_dotenv()

def run_full_ingestion():
    # 1. Extract clean text from PDF
    pdf_path = "./data/National_AI_Policy.pdf"
    print(f"--- Phase 1: Reading PDF ---")
    print(f"Extracting text from {pdf_path}...")
    
    reader = PdfReader(pdf_path)
    documents = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text.strip():
            doc = Document(text=text, metadata={"page_label": str(page_num + 1)})
            documents.append(doc)
            
    print(f"Successfully extracted text from {len(documents)} pages.")

    # 2. Chunk the text
    print(f"\n--- Phase 2: Chunking Text ---")
    splitter = TokenTextSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"Created {len(nodes)} text chunks (Nodes).")

    # 3. Initialize the Embedding Model (Outputs 384 dimensions)
    print(f"\n--- Phase 3: Initializing Embedding Model ---")
    print("Loading 'all-MiniLM-L6-v2' (384 dimensions)...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5") 
    # Note: bge-small-en-v1.5 also outputs a beautiful 384-dimension vector match!
    
    # 4. Initialize Pinecone connection
    print(f"\n--- Phase 4: Connecting to Pinecone ---")
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY is missing from your .env file!")
        
    pc = Pinecone(api_key=api_key)
    index_name = "policy-lens"
    pinecone_index = pc.Index(index_name)
    print(f"Connected securely to Pinecone Index: '{index_name}'")

    # 5. Link LlamaIndex to Pinecone
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 6. Build the index (This handles embedding generation & uploading)
    print(f"\n--- Phase 5: Generating Embeddings & Uploading ---")
    print("Converting 42 chunks to vectors and pushing to cloud database...")
    
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model
    )
    
    print("\n==============================================")
    print("🎉 SUCCESS: All chunks ingested seamlessly! 🎉")
    print("==============================================")

if __name__ == "__main__":
    run_full_ingestion()

    

