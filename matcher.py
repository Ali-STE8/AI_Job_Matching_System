import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

jobs = pd.read_csv("jobs.csv")

documents = jobs["title"] + " " + jobs["description"]

# TF-IDF model
vectorizer = TfidfVectorizer()
tfidf_vectors = vectorizer.fit_transform(documents)

# Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")
job_embeddings = model.encode(documents.tolist())


def tfidf_match(query, top_k=5):
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, tfidf_vectors)[0]

    results = jobs.copy()
    results["score"] = scores

    return results.sort_values("score", ascending=False).head(top_k)


def semantic_match(query, top_k=5):
    query_embedding = model.encode([query])
    scores = cosine_similarity(query_embedding, job_embeddings)[0]

    results = jobs.copy()
    results["score"] = scores

    return results.sort_values("score", ascending=False).head(top_k)


if __name__ == "__main__":
    query = input("Enter your skills: ")

    print("\nTF-IDF Results:")
    print(tfidf_match(query)[["title", "score"]].to_string(index=False))

    print("\nSemantic Search Results:")
    print(semantic_match(query)[["title", "score"]].to_string(index=False))