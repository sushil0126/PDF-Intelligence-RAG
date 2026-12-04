# RAG-Python-Tutorial-QA

📚 Retrieval-Augmented Generation (RAG) pipeline over a PDF using LangChain, FAISS, MiniLM embeddings and Qwen2.5-0.5B-Instruct

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Technologies Used](#️-technologies-used)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Embeddings and Vector Store](#-embeddings-and-vector-store)
- [Retrieval](#-retrieval)
- [Answer Generation (LLM)](#-answer-generation-llm)
- [RAG Pipeline Function](#-rag-pipeline-function)
- [Model Evaluation](#-model-evaluation)
- [Results](#-results)
- [Observations and Limitations](#-observations-and-limitations)
- [Project Structure](#-project-structure)
- [How to Run the Project](#-how-to-run-the-project)
- [Future Improvements](#-future-improvements)

## 📌 Project Overview

This project builds a complete **Retrieval-Augmented Generation (RAG)** system that answers questions about a PDF document, *Non-Programmer's Tutorial for Python 3* (126 pages, Wikibooks).

Instead of relying only on what a language model memorized during training, the pipeline first **retrieves** the most relevant passages from the PDF and then asks a small LLM to **answer using only that retrieved context**. This keeps answers grounded in the source document and runs entirely locally, with no external API.

> **No model training is involved.** Both models, the embedding model (`all-MiniLM-L6-v2`) and the LLM (`Qwen2.5-0.5B-Instruct`), are used **as pretrained, with their weights unchanged**. There is no fine-tuning, no gradient updates and no training loop. The PDF's knowledge is added at inference time through retrieval, not by changing the model.

The project follows a complete RAG workflow:

- PDF loading and text chunking
- Embedding generation with a sentence-transformer model
- Vector storage and similarity search with FAISS
- Retriever creation (top-3 chunks)
- Prompt construction using the model's chat template
- Answer generation with Qwen2.5-0.5B-Instruct
- Evaluation on 10 question–reference-answer pairs (answer similarity, context similarity, latency)

**Training vs. RAG:** fine-tuning would bake the document's knowledge into the model's weights. RAG leaves the weights alone and supplies the relevant text in the prompt, so the document can be swapped or updated just by re-indexing it, with no retraining.

## 🛠️ Technologies Used

- Python
- LangChain (`langchain_text_splitters`, `langchain_community`, `langchain_huggingface`)
- PyMuPDF (PDF loading)
- Hugging Face Transformers
- Sentence-Transformers (`all-MiniLM-L6-v2`)
- FAISS
- PyTorch (Apple Silicon MPS)
- Scikit-learn

## 📂 Dataset

- **Source document:** *Non-Programmer's Tutorial for Python 3* (Wikibooks, June 24, 2024)
- **Format:** PDF, 126 pages
- **Loader:** `PyMuPDFLoader` (one `Document` per page, with page metadata)

## 🧹 Data Preprocessing

- Loaded the PDF into 126 page-level documents
- Split the text into chunks with `RecursiveCharacterTextSplitter`:

| Parameter | Value |
|---|---|
| Chunk size | 100 characters |
| Chunk overlap | 20 characters |
| Length function | `len` |
| Separator regex | `False` |

- Result: **3,080 chunks**, each keeping its original metadata (source, page number, etc.)

> The very small chunk size was chosen to demonstrate the splitter. See [Observations and Limitations](#-observations-and-limitations) for its effect on retrieval quality.

## 🔢 Embeddings and Vector Store

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (pretrained, used as is, not fine-tuned)
- **Embedding dimension:** 384
- **Normalization:** enabled (`normalize_embeddings=True`)
- **Device:** Apple Silicon GPU (`mps`)
- Generated embeddings for all 3,080 chunks with `embed_documents`
- Built a **FAISS** vector store from the precomputed embeddings using `FAISS.from_embeddings`, keeping each chunk's metadata
- Vector store size: 3,080 vectors

## 🔍 Retrieval

- Query is embedded with the same model (`embed_query`, 384 dimensions)
- Similarity search returns the **top 3** most similar chunks (`k=3`)
- A LangChain retriever (`search_type="similarity"`, `k=3`) wraps the vector store
- The retrieved chunks are joined with blank lines into a single context string

## 🤖 Answer Generation (LLM)

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Class | `AutoModelForCausalLM` |
| Device | Apple Silicon GPU (MPS) |
| Max new tokens | 512 |
| Mode | Inference only (pretrained weights, no fine-tuning) |

**System prompt:**

> Answer the question using only the provided context. If the context is insufficient, say so.

The user message contains the retrieved context and the question. The prompt is formatted with `tokenizer.apply_chat_template(..., add_generation_prompt=True)`, then tokenized and passed to `model.generate`. Only the newly generated tokens are decoded (the input prompt tokens are sliced off) to produce the final answer.

## 🔁 RAG Pipeline Function

All steps are wrapped in a single function:

```python
answer, context = rag_pipelines("What are lists in Python?")
```

It performs: **retrieve → build context → build prompt → generate → decode**, and returns both the generated answer and the retrieved context (useful for evaluation).

## 📈 Model Evaluation

An evaluation set of **10 questions with reference answers** was created from the tutorial, covering:

comments, `input()`, `while` loops, `if/else`, functions, lists, `range`, dictionaries, `import`, and file reading/writing.

For every question, the pipeline recorded the generated answer, retrieved context and response latency. Three metrics were computed:

- **Answer similarity** → Cosine similarity between the embeddings of the reference answer and the generated answer
- **Context similarity** → Cosine similarity between the embeddings of the retrieved context and the generated answer
- **Latency** → End-to-end time per question (retrieval + generation), in seconds

## 🏆 Results

| Metric | Score |
|---|---|
| Average cosine similarity (reference vs. generated) | 0.7588 |
| Average context similarity (retrieved context vs. generated) | 0.7192 |
| Average latency | 1.98 seconds |

- The generated answers are semantically fairly close to the reference answers (~0.76).
- Answers are also reasonably close to the retrieved context (~0.72), showing the model mostly stays within the provided text.
- The whole pipeline runs locally in about **2 seconds per question** on Apple Silicon.

## ⚠️ Observations and Limitations

- **Chunks are too small.** With 100-character chunks, a retrieved chunk often holds only a fragment. For "What are lists in Python?", the top-3 chunks included a URL and a footnote instead of a full explanation of lists, so the model had little to work with.
- **The model sometimes answers beyond the context.** For example, the "comments" answer mentions debugging and documentation, which were not in the retrieved text. A 0.5B model does not always follow the "use only the context" instruction.
- **Cosine similarity is a rough metric.** It measures semantic closeness, not factual correctness or faithfulness, so a fluent but wrong answer can still score well.
- **Small evaluation set.** Ten questions give only a rough indication of quality.

## 📁 Project Structure

```
RAG-Python-Tutorial-QA
│
├── Tutorial_for_Python.pdf
├── document_Q&A_RAG.ipynb
└── README.md
```

## 🚀 How to Run the Project

1. Clone the repository

```bash
git clone https://github.com/<sushil0126>/<PDF-Intelligence-RAG>.git
```

2. Navigate to the project directory

```bash
cd <PDF-Intelligence-RAG>
```

3. Install dependencies

```bash
pip install langchain-text-splitters langchain-community langchain-huggingface \
    pymupdf sentence-transformers faiss-cpu transformers torch scikit-learn jupyter
```

4. Download the PDF (*Non-Programmer's Tutorial for Python 3*) and update the path:

```python
loader = PyMuPDFLoader("path/to/Non-Programmers_Tutorial_for_Python_3.pdf")
```

5. Run Jupyter Notebook

```bash
jupyter notebook
```

6. Open the notebook and run all cells step by step.

> **Note:** The notebook uses `mps` (Apple Silicon). On a CUDA machine, change the device to `"cuda"`; on CPU-only machines, use `"cpu"` (and remove `device_map="auto"` if needed).

## 🔮 Future Improvements

- Increase chunk size (e.g., 500–1000 characters) with larger overlap for more meaningful retrieval
- Add a reranker, or tune `k` and try MMR search
- Optionally fine-tune the LLM (e.g., with LoRA) on domain Q&A data and compare it against plain RAG
- Use a larger or stronger LLM (e.g., Qwen2.5-1.5B/3B/7B) for better instruction following
- Add retrieval metrics (hit rate, MRR) and faithfulness/groundedness checks
- Use LLM-as-a-judge, ROUGE or BERTScore alongside cosine similarity
- Expand the evaluation set beyond 10 questions
- Persist the FAISS index to disk (`save_local`) so embeddings need not be recomputed
- Show source page numbers alongside each answer
- Build an interactive demo using Streamlit or Gradio