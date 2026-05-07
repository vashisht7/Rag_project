# Local PDF RAG Engine

This project is a lightweight, fully local Retrieval-Augmented Generation (RAG) system. It allows you to place PDF documents into a folder and ask questions about them using a local Large Language Model (LLM) powered by **Ollama**, **LangChain**, and **ChromaDB**. 

Because all models run locally on your machine, your data remains 100% private.

## Features
- **Local Embeddings:** Uses `nomic-embed-text` to turn PDF text into vector representations.
- **Local Generation:** Uses `gemma4:e4b` (a localized Google Gemma model) to read the context and generate answers.
- **Vector Storage:** Uses `ChromaDB` to persistently store your embedded PDFs so you only have to build the database once.

---

## Getting Started

### 1. Prerequisites
You must have [Ollama](https://ollama.com/) installed and running on your machine.
Before running the code, pull the required models by running these commands in your terminal:
```bash
ollama pull nomic-embed-text
ollama pull gemma4:e4b
```

### 2. Setup the Environment
Activate your Python virtual environment and ensure dependencies are installed:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Test your connection to the local LLM to ensure Ollama is working:
```bash
python test_model.py
```

### 3. Usage
1. **Add Data:** Place any PDF files you want to query into the `data/` folder.
2. **Build the Database:** Run the build command. This reads your PDFs, chunks them into pieces, and creates vector embeddings inside the `vector_db/` folder.
   ```bash
   python rag_engine.py build
   ```
3. **Ask Questions:** Ask questions about your documents using the query command.
   ```bash
   python rag_engine.py query "What are the main findings in the document?"
   ```

---

## Code Breakdown (`rag_engine.py`)

The main logic lives in `rag_engine.py`, which is split into two primary functions:

### 1. `build_vector_store()`
This function is responsible for **ingestion**.
- **Loading:** It uses Langchain's `PyPDFLoader` to read all PDFs inside the `./data` directory.
- **Chunking:** It uses `RecursiveCharacterTextSplitter` to split the document pages into smaller 1000-character chunks with a 100-character overlap. This ensures that paragraphs or sentences aren't cleanly cut in half, preserving context.
- **Embedding:** It passes those text chunks through `OllamaEmbeddings` (using the `nomic-embed-text` model) to convert the text into numerical vectors.
- **Storing:** Finally, it saves those vectors into a persistent local database using `Chroma`.

### 2. `query_rag_engine(query)`
This function is responsible for **retrieval and generation**.
- **Retrieval:** When you ask a question, it loads the Chroma database and finds the top 4 text chunks whose vectors mathematically align closest with your question.
- **Context Formatting:** It joins those 4 chunks of text together into a single "Context" block.
- **Generation:** It injects that context, along with your original question, into a custom `PromptTemplate`. It then sends that prompt to the local `gemma4:e4b` LLM, instructing it to provide a bulleted summary using *only* the context provided.
