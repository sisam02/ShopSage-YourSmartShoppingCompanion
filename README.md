# 🛍️ ShopSage — Ecommerce AI Assistant

An intelligent ecommerce chatbot that combines **RAG (Retrieval-Augmented Generation)** with **Agentic AI tool calling** — powered by Groq LLaMA 3.3 70B, Qdrant, and Supabase.

Ask about products from a PDF catalog, check live stock levels, and place orders — all through a clean Streamlit chat interface.

---

## ✨ Features

- 📚 **Product Q&A** — answers questions from a PDF product catalog using semantic search
- 📦 **Stock Checking** — queries live inventory from Supabase in real time
- 🛒 **Purchase Flow** — buys products by decrementing stock in the database
- 🧠 **Smart Routing** — automatically detects intent and routes to the right pipeline
- 💬 **Chat UI** — dark-themed Streamlit interface with chat history and intent badges

---

## 🏗️ Architecture

```
User Input
    │
    ▼
Intent Detection (regex)
    │
    ├── "buy" / "stock"  ──→  Tool-Calling Agent  ──→  Supabase (PostgreSQL)
    │
    └── everything else  ──→  RAG Pipeline        ──→  Qdrant (Vector DB)
                                                            │
                                                     PDF Product Catalog
```

---

## 📁 Project Structure

```
├── Backend/
│   ├── Rag/
│   │   ├── ecommerce_products_rag.pdf          # Product catalog (source of truth)
│   │   ├── document_loader_text_splitter_01.py # Load & chunk the PDF
│   │   ├── vector_store_02.py                  # Embed chunks → store in Qdrant
│   │   ├── retriver_03.py                      # Similarity search from Qdrant
│   │   ├── rag_chain_04.py                     # RAG chain with Groq LLM
│   │   ├── main_05.py                          # Unified entry point (RAG + Agent)
│   │   └── .env                                # GROQ_API_KEY
│   │
│   └── Agent/
│       ├── agent.py                            # Full LangChain AgentExecutor
│       ├── main.py                             # Entry point for agent version
│       ├── tools/
│       │   └── database_tools.py               # check_stock & buy_product tools
│       └── db/
│           ├── connection.py                   # Supabase client
│           ├── seed.py                         # One-time DB seeder (50 products)
│           └── .env                            # SUPABASE_URL & SUPABASE_KEY
│
├── Frontend/
│   └── app.py                                  # Streamlit chat UI
│
├── qdrant_storage/                             # Local Qdrant data (auto-generated)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | [Groq](https://console.groq.com) — LLaMA 3.3 70B Versatile |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector DB | [Qdrant](https://qdrant.tech) (local via Docker) |
| Relational DB | [Supabase](https://supabase.com) (PostgreSQL) |
| Framework | [LangChain](https://langchain.com) |
| Frontend | [Streamlit](https://streamlit.io) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Docker](https://www.docker.com/) (for Qdrant)
- A free [Groq](https://console.groq.com) account
- A free [Supabase](https://supabase.com) project

---

### 1. Clone the repository

```bash
git clone https://github.com/Pukar77/Ecommerce-Agent.git
cd Ecommerce-Agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create `Backend/Rag/.env`:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Create `Backend/Agent/db/.env`:
```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key
```

### 4. Set up the Supabase table

In your Supabase project → **SQL Editor**, run:

```sql
CREATE TABLE products (
    id         SERIAL PRIMARY KEY,
    product_id INT UNIQUE NOT NULL,
    name       TEXT NOT NULL,
    stock      INT NOT NULL DEFAULT 2
);
```

### 5. Seed the database

```bash
python Backend/Agent/db/seed.py
```

This inserts 50 products (`Smart Item 1` → `Smart Item 50`), each with `stock = 2`.

### 6. Start Qdrant (local vector database)

```bash
docker run -p 6333:6333 -v ${PWD}/qdrant_storage:/qdrant/storage qdrant/qdrant
```

Leave this terminal running.

### 7. Run the Streamlit app

```bash
streamlit run Frontend/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

> **First launch:** The app will automatically load the PDF, chunk it, embed it, and store it in Qdrant. This takes ~1–2 minutes and only happens once.

---

## 💬 Example Queries

| Query | Route | Action |
|---|---|---|
| `"What is Product 5?"` | RAG | Searches Qdrant, answers from PDF |
| `"Tell me the price of Product 12"` | RAG | Retrieves product details |
| `"Is Product 7 in stock?"` | Agent → check_stock | Queries Supabase |
| `"How many units of Product 3 are left?"` | Agent → check_stock | Queries Supabase |
| `"Buy Product 8"` | Agent → buy_product | Decrements stock in Supabase |
| `"I want to purchase Product 22"` | Agent → buy_product | Decrements stock in Supabase |

---

## 🔄 How the RAG Pipeline Works

```
PDF Catalog
    │
    ▼  document_loader_text_splitter_01.py
Chunks (1000 chars, 200 overlap)
    │
    ▼  vector_store_02.py
Embeddings → Qdrant Collection
    │
    ▼  retriver_03.py
Similarity Search (top-k chunks)
    │
    ▼  rag_chain_04.py
Groq LLM → Final Answer
```

**Smart product number matching:** When a specific product number is mentioned (e.g. "Product 7"), the retriever fetches 30 candidates and filters to only chunks containing the exact `"Product 7:"` marker — preventing false matches from similarly numbered products.

---

## ⚙️ Two Entry Points

| File | Approach |
|---|---|
| `Backend/Rag/main_05.py` | Manual regex-based intent routing (CLI) |
| `Backend/Agent/main.py` | Full LangChain AgentExecutor — LLM decides which tool to call (CLI) |
| `Frontend/app.py` | Streamlit UI — uses the `main_05.py` routing logic |

---

## 📄 License

Rimal License — feel free to use, modify, and distribute.
