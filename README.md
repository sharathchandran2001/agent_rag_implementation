# ollama pull embeddinggemma
# ollama pull llama3.2
# ollama pull nomic-embed-text



python -m nltk.downloader punkt punkt_tab averaged_perceptron_tagger


# uvicorn app:app --reload --port 8000

curl -X POST "http://localhost:8000/query" \
-H "Content-Type: application/json" \
-d '{"question": "Why AI + ML Fusion?"}'