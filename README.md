# DocLens AI

Ask questions about a PDF and check the supporting page. DocLens preserves table cells and image crops so the reader can trace a number to its source.

[Try the interactive sample](https://doclens-ai-kamalani09.vercel.app) · [Engineering guide](DocLens-V3-Guide.pdf) · [21-second walkthrough](DocLens-walkthrough.mp4) · [Sample report](sample.pdf)

![West in June, with 250 units shown beside the supporting table](preview.png)

## Choose a mode

| Mode | What runs |
| --- | --- |
| [Browser demo](https://doclens-ai-kamalani09.vercel.app) | Static JavaScript in docs/ matches 21 sample values using pre-extracted data. No uploads or model calls. |
| Streamlit sample | demo.py shows the synthetic PDF, structured evidence, plain-text comparison and saved benchmarks. |
| Full desktop app | app.py accepts unlocked PDFs up to 15 MB and 30 pages. Supports local semantic models and optional Gemma review. |

## Run locally

Tested on Windows with Python 3.14. Install Tesseract with English data on PATH. In an activated virtual environment at the repository root run

```sh
python -m pip install -r requirements.txt
python fetch_models.py
python -m streamlit run app.py
```

The download script fetches BGE-small-en-v1.5 and the AVX2 quantized MS MARCO MiniLM-L6-v2 cross-encoder from Hugging Face. Chroma can download its MiniLM embedding model on first use. For optional local review, start Ollama and run `ollama pull gemma3:4b`. Enable Local vision before indexing. For the sample only, use `python -m streamlit run demo.py`.

## How a question gets answered

```mermaid
flowchart TD
    PDF[PDF] --> P[PyMuPDF blocks and table geometry]
    P --> E[Text, complete tables and Tesseract OCR]
    E --> I[BGE vectors and BM25 statistics]
    Q[Question] --> F{Unique supported field or calculation?}
    E --> F
    F -->|Yes| A[Answer and page evidence]
    F -->|No| R[Semantic routing and hybrid ranking]
    I --> R
    R --> C[Cross-encoder scores up to ten candidates]
    C --> S[Ranked excerpt or optional Gemma passage selection]
    S --> A
    S --> U[Insufficient evidence]
```

The local app can send retrieved images to a vision model on request. Table calculations use parsed values. A relevant excerpt can still be incomplete or misread, so review the original page.

## Local HTTP API

Run `python -m uvicorn api:app --host 127.0.0.1 --port 8000`. GET /health checks availability. POST /ask accepts multipart file, question, model and baseline. Each request prepares the document again.

```sh
curl -F "file=@sample.pdf" -F "question=What was West in June?" http://127.0.0.1:8000/ask
```

## Evaluation

[Development cases](v3-development.csv) · [Reserved cases](v3-holdout.csv) · [Sample comparison](results.csv)

The recorded local run passed 140/140 generated checks, including 20 correct refusals. Plain-text labelled lookup passed 40/140. The two batches reuse question templates, and the baseline has no OCR or model review. These scores describe this fixture suite only. They cannot establish production accuracy or isolate the effect of reranking.

Backend median was approximately 10 ms and P95 was 5.61 seconds after indexing. Hardware, cold starts and model calls affect latency. Text checks look for phrases, numeric checks look for values, and citations are checked against expected pages and evidence. Review individual CSV rows before drawing conclusions.

Run `python demo_check.py` for a Streamlit smoke test. Run `python v3_check.py` after downloading models. With Ollama running, use `python evaluate_v3.py` and `python evaluate_v3.py --holdout` to regenerate both CSV files.

## Boundaries

The demo uses a fictional shipment report. Keep private uploads local. Optional disk caching stores content unencrypted. An explicitly enabled Gemini action can transmit selected evidence externally. Do not expose the local API publicly without authentication, resource limits and storage isolation. Narrow form readers are layout dependent. See [deployment notes](DEPLOY.md) and [technical Q&A](INTERVIEW.md).
