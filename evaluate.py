import pandas as pd
import time
from matcher import tfidf_match, semantic_match

tests = pd.read_csv("test_queries.csv")


def evaluate(name, match_function):

    correct = 0
    recall = 0
    mrr = 0
    total_time = 0

    details = []

    # Warm up the model before measuring
    match_function("software development", 5)

    for _, row in tests.iterrows():

        query = row["query"]
        expected = row["expected_id"]

        start = time.perf_counter()

        results = match_function(query, 5)

        end = time.perf_counter()

        elapsed = (end - start) * 1000
        total_time += elapsed

        predictions = results["id"].tolist()

        if predictions[0] == expected:
            correct += 1

        rank = 0

        if expected in predictions:
            recall += 1
            rank = predictions.index(expected) + 1
            mrr += 1 / rank

        details.append({
            "query": query,
            "expected_id": expected,
            "predicted_id": predictions[0],
            "rank": rank,
            "latency_ms": elapsed
        })

    total = len(tests)

    pd.DataFrame(details).to_csv(
        name + "_details.csv", index=False
    )

    return {
        "Method": name,
        "Accuracy": round(correct / total, 4),
        "Recall@5": round(recall / total, 4),
        "MRR@5": round(mrr / total, 4),
        "Latency_ms": round(total_time / total, 4)
    }


results = [
    evaluate("TF-IDF", tfidf_match),
    evaluate("Semantic Search", semantic_match)
]

report = pd.DataFrame(results)

print("\nTotal test queries:", len(tests))
print("\nEVALUATION RESULTS\n")
print(report.to_string(index=False))

report.to_csv("evaluation_results.csv", index=False)

print("\nResults saved successfully.")