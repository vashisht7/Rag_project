import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

# Configuration
DATA_FOLDER = "./data"
VECTOR_DB_DIR = "./vector_db"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma4:e4b"

def build_vector_store():
    """Reads PDFs, chunks text, creates embeddings, and saves to ChromaDB."""
    print(f"Reading PDFs from {DATA_FOLDER}...")
    
    # Create the data directory if it doesn't exist
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        print(f"Created '{DATA_FOLDER}' folder. Please place your PDFs in this folder and rerun the build command.")
        return

    pdf_files = glob.glob(os.path.join(DATA_FOLDER, "*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in the '{DATA_FOLDER}' folder. Please add some and try again.")
        return

    documents = []
    for pdf_file in pdf_files:
        print(f"Loading {pdf_file}...")
        loader = PyPDFLoader(pdf_file)
        documents.extend(loader.load())

    print(f"Loaded {len(documents)} total pages across all PDFs.")

    # Chunk text into 1000 characters with 10% (100 characters) overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    # Initialize Embeddings and Vector Store
    print(f"Initializing embedding model: {EMBEDDING_MODEL}")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print(f"Building Chroma DB at '{VECTOR_DB_DIR}'...")
    # This automatically persists the DB in newer versions of ChromaDB / Langchain Chroma wrapper
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    print("Vector database successfully built and stored!")


def query_rag_engine(query: str):
    """Loads the database, retrieves relevant chunks, and queries the LLM."""
    if not os.path.exists(VECTOR_DB_DIR):
        print(f"Vector Database not found at '{VECTOR_DB_DIR}'. Please build it first.")
        return

    print("Loading vector database and embedding model...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=VECTOR_DB_DIR, 
        embedding_function=embeddings
    )

    print(f"Retrieving relevant chunks for: '{query}'")
    # Retrieve the top 4 most relevant chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(query)
    
    if not relevant_docs:
        print("No heavily relevant context was found in the database. Going to ask the LLM anyway.")
    
    context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])
    
    print("\nSending context to LLM for a bulleted summary...")
    llm = Ollama(model=LLM_MODEL)
    
    # Define a prompt template specifically asking for a bulleted summary
    prompt_template = PromptTemplate.from_template(
        "You are an expert AI assistant. Provide a concise, bulleted summary that directly answers the user's question, using ONLY the context provided below.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Bulleted Summary:"
    )
    
    prompt = prompt_template.format(context=context, question=query)
    
    # Perform the inference
    response = llm.invoke(prompt)
    
    print("\n---------- GENERATED RESPONSE ----------")
    print(response)
    print("--------------------------------------")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        if command == "build":
            build_vector_store()
        elif command == "query" and len(sys.argv) > 2:
            question = " ".join(sys.argv[2:])
            query_rag_engine(question)
        else:
            print("Usage:")
            print("  python rag_engine.py build")
            print("  python rag_engine.py query \"Your question here\"")
    else:
        print("Please provide a command. Example usage:")
        print("  python rag_engine.py build")
        print("  python rag_engine.py query \"What are the main findings?\"")
