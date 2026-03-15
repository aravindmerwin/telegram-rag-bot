# Technology & AI FAQ

## What is Machine Learning?

Machine Learning (ML) is a branch of artificial intelligence that enables systems to learn from data and improve their performance over time without being explicitly programmed. ML algorithms identify patterns in data to make decisions or predictions.

There are three main types of machine learning:
- Supervised Learning: The model learns from labeled training data (e.g., image classification, spam detection).
- Unsupervised Learning: The model finds hidden patterns in unlabeled data (e.g., clustering, dimensionality reduction).
- Reinforcement Learning: The model learns by receiving rewards or penalties for actions taken in an environment.

## What is a Large Language Model (LLM)?

A Large Language Model is a type of AI model trained on vast amounts of text data to understand and generate human language. LLMs like GPT-4, Claude, and Llama can perform tasks like writing, summarization, translation, and question answering.

LLMs are based on the Transformer architecture introduced in the paper "Attention Is All You Need" (2017). They use a mechanism called self-attention to understand the relationship between words in a sentence.

## What is Retrieval-Augmented Generation (RAG)?

RAG is a technique that combines information retrieval with language model generation. Instead of relying solely on what an LLM was trained on, RAG fetches relevant documents from an external knowledge base at query time and uses them as context for the model's response.

RAG helps reduce hallucination (making up facts) and keeps answers grounded in real, up-to-date information.

## What is a Vector Database?

A vector database stores data as high-dimensional numerical vectors (embeddings). It enables fast similarity search — finding the most semantically similar items to a given query. Examples include Pinecone, Weaviate, Chroma, and FAISS.

In RAG systems, documents are embedded into vectors and stored in a vector database. At query time, the query is also embedded and the closest document vectors are retrieved.

## What is Python?

Python is a high-level, general-purpose programming language known for its readability and simplicity. It is widely used in data science, machine learning, web development, and automation. Python's large ecosystem of libraries (NumPy, Pandas, PyTorch, TensorFlow, scikit-learn) makes it the leading language for AI and ML development.
