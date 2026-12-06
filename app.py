import streamlit as st
import time
import re
from matcher import tfidf_match, semantic_match

st.set_page_config(page_title="AI Job Matching System")

st.title("AI Job Matching System")

st.write("Find suitable jobs based on your skills and experience.")

query = st.text_area(
    "Enter your CV information or skills:"
)

method = st.selectbox(
    "Matching Method",
    ["Semantic Search", "TF-IDF"]
)

top_k = st.slider("Number of results", 1, 10, 5)

if st.button("Find Matching Jobs"):

    if not query.strip():
        st.warning("Please enter your skills first.")

    else:
        start = time.perf_counter()

        if method == "Semantic Search":
            results = semantic_match(query, top_k)
        else:
            results = tfidf_match(query, top_k)

        end = time.perf_counter()

        st.success("Matching completed!")

        st.write(
            f"Search time: {(end - start) * 1000:.2f} ms"
        )

        st.subheader("Recommended Jobs")

        query_words = set(
            re.findall(r"\w+", query.lower())
        )

        for rank, (_, job) in enumerate(
            results.iterrows(), start=1
        ):
            st.markdown(f"### {rank}. {job['title']}")

            st.write("Job description:", job["description"])

            st.write(
                f"Similarity score: {job['score']:.4f}"
            )

            job_words = set(
                re.findall(r"\w+", job["description"].lower())
            )

            common = query_words.intersection(job_words)

            if common:
                st.write(
                    "Shared terms:",
                    ", ".join(sorted(common))
                )
            elif method == "Semantic Search":
                st.write(
                    "No exact shared terms. Ranked using semantic similarity."
                )
            else:
                st.write("No exact matching keywords.")

            st.divider()

        st.subheader("Similarity Score Chart")

        st.bar_chart(
            results.set_index("title")["score"]
        )