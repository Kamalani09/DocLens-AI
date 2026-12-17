# DocLens AI interview practice

## A 45-second introduction

I built DocLens to investigate why PDF question answering loses numerical context. When a table is flattened, the word West and the value 250 can appear far apart. I preserved cell relationships, added OCR for printed labels, and kept original page references. Direct lookups handle unambiguous values. For less structured questions I use BGE, BM25 and cross-encoder reranking, with optional local Gemma evidence selection. I compared the pipeline against plain-text lookup on generated PDFs and tracked failures on real layouts.

## Technical questions

**Why combine lexical and semantic search?** BM25 helps with rare labels and exact terms. Dense retrieval handles paraphrases. I add a normalized BM25 contribution to vector similarity, then rerank a small candidate set.

**Where do vectors live?** V3 keeps a per-document matrix in memory. Saving to the local SQLite cache is optional. The older retrieval path and baseline use Chroma. The V3 passage index is distinct from that collection.

**What does the cross-encoder do?** It jointly scores each question and passage pair among ten candidates. The score indicates relevance. It does not certify a fact or represent a calibrated probability.

**How do you control hallucinations?** For supported operations I use cell values and arithmetic. For ambiguous passages the local reader can choose a candidate ID or decline. I validate the ID and show source text. Wrong candidate selection remains possible.

**How does vision work?** Tesseract reads printed labels and the app preserves the original crops. Optional Gemma 3 4B can describe images during ingestion or inspect selected evidence. Unlabelled charts and low resolution scans remain difficult.

**What does the API return?** POST /ask returns the answer, support flag, pages, evidence, route and preparation and answer times. GET /health is a liveness check. The API currently reprocesses uploads per call.

**How did you evaluate it?** I tested 140 generated questions across seven categories. The result was 140 passes versus 40 for a limited plain-text baseline. I would avoid claiming universal accuracy. Many numeric cases reuse templates and the baseline lacks the same reader.

**What is Recall@5?** For answerable questions, I check whether at least one of the top five passages contains the expected phrase on the expected page. It is measured separately from final answer correctness.

**What made the system faster?** Precomputing embeddings, avoiding repeated model calls on unambiguous fields and caching results. The recorded median hides slow model paths, so I also report P95, cold-start and preparation time.

**Describe a failure you debugged.** A native PDF layout crash terminated Streamlit. I isolated Windows upload parsing in a child process and disabled the problematic optional layout pass. In another case a bare total matched a single field in a document with several tables. I routed aggregates through ambiguity checks.

**How would you support multiple users?** Keep document state per user, authorize access to stored documents, isolate caches, queue inference with limits and test concurrent uploads. The public demonstration only exposes a synthetic fixture.

**What would you change next?** Create an independently annotated set of new PDFs, compare competing retrievers with the same reader, measure unsupported answers and test cold and warm latency under concurrent use.

## Two-minute demo

1. Show West in June and point to the 250 cell on page 1.
2. Switch to Harbor and verify the 416 bar label on page 2.
3. Open the inventory scan and check 519 on page 3.
4. Explain that the web demo runs sample matching. Show the local Streamlit app for a new document, model selection and timing.
5. Close with one failure, its fix and what the tests still cannot establish.
