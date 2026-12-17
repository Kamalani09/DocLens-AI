# DocLens AI | Interactive sample
Use demo.py as the Streamlit entry point. This version shares the read-only synthetic sample index, accepts questions and shows saved benchmark results. No upload, user PDF storage or Ollama is required. No API keys are needed. Questions remain in Streamlit session state. Avoid sensitive inputs.

## Preview
On the original Windows PC use Preview.cmd in the project folder and open http://localhost:8502. On another system install Python 3.14, Tesseract English and requirements.txt. Run python -m streamlit run demo.py. Verify with python demo_check.py. The initial Chroma MiniLM download requires internet access. Loading can take several minutes.

## Deployment checklist
Use a dedicated repository containing the extracted files at its root. Set the main file to demo.py and install the OS packages in packages.txt. For Docker use docker build -t doclens-demo . then docker run --rm -p 127.0.0.1:8501:8501 doclens-demo. The image runs the sample only. Test cold starts, available RAM and model downloads on the host. Confirm the hosting plan, license obligations and rate limits before making it public. The local API is not exposed.

## Acceptance checks
Compare West in June (250, page 1), Harbor dispatches (416, page 2) and Inventory count (519, page 3). Switch the benchmark to Alphabet 2024. Those exact-label questions informed parser development. The report itself is excluded. Source [Alphabet annual report](https://s206.q4cdn.com/479360582/files/doc_downloads/annualreport2024-web.pdf#page=58), PDF pages 58 and 70.
Use Get answer first, then Compare with text only for the optional baseline. Re-index to clear the session cache.
