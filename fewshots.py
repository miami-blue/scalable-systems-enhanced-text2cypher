from fastembed import TextEmbedding
import json, numpy as np
from pathlib import Path

# Initialize the embedding model once (downloads model on first use)
MODEL = TextEmbedding()

# Paths for the stored examples and their precomputed embeddings
BANK_PATH = Path("data/example_questions.json")
EMB_PATH = Path("data/few_shots_embeddings.npz")

def build_embeddings(bank_path=BANK_PATH, out_path=EMB_PATH):
    """
    Build and save embeddings for all example questions.

      - Loads example question/cypher pairs from JSON
      - Turns each into a combined text representation
      - Computes embeddings for all examples
      - Normalizes the vectors (so dot product = cosine similarity)
      - Saves both vectors and examples into a .npz file
    """

    examples = json.loads(bank_path.read_text())
    # Combine texts for embedding
    texts = [row["question"] for row in examples]
    vectors = np.vstack(list(MODEL.embed(texts)))
    # Normalize each vector so cosine similarity can be computed via dot product
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # Save embeddings and raw examples together in an NPZ file
    np.savez(out_path, vectors=vectors, examples=np.array(examples, dtype=object))

def load_embeddings(emb_path=EMB_PATH):
    data = np.load(emb_path, allow_pickle=True)
    # Return embeddings matrix and the original example objects
    return data["vectors"], data["examples"].tolist()

def top_k(question: str, k=3, emb_path=EMB_PATH):
    """
    Given a new question, return the top-k most similar stored examples.

      - Load stored embeddings and example metadata
      - Embed the incoming question
      - Normalize query vector
      - Compute cosine similarity via dot product
      - Select the top-k most similar examples
    """

    vectors, examples = load_embeddings(emb_path)
    query_vec = np.vstack(list(MODEL.embed([question])))
    # Normalize the query vector for cosine similarity
    query_vec /= np.linalg.norm(query_vec)
    # Compute cosine similarity
    sims = (vectors @ query_vec.T).squeeze()
    # Get indices of the highest similarity scores
    idx = np.argsort(-sims)[:k]
    print("Similar matches:", [examples[i] for i in idx])
    return [examples[i] for i in idx]