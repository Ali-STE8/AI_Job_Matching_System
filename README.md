# AI Job Matching System

SWE015 - Introduction to Large Language Models

## Description

This application recommends suitable jobs based on
the user's CV information, skills and experience.

## Methods

- TF-IDF keyword matching
- Sentence Transformer semantic matching
- Cosine similarity ranking

## Installation

Python 3.12 is recommended.

pip install -r requirements.txt

## Run the application

python -m streamlit run app.py

## Run the evaluation

python evaluate.py

## Dataset

20 synthetic job descriptions and 30 test queries.

## Evaluation Metrics

- Top-1 Accuracy
- Recall@5
- MRR@5
- Average latency

## AI Usage

ChatGPT was used for project planning, code
generation, debugging assistance and documentation.

## Developer

Ali Abbara