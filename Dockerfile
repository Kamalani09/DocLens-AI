FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt packages.txt ./
RUN apt-get update && xargs apt-get install -y --no-install-recommends < packages.txt && pip install --no-cache-dir -r requirements.txt
COPY app.py demo.py grounding.py semantic_v3.py identity_field.py voter_form.py upload_reader.py evidence.py layout.py engine.py router.py runtime_v2.py grid.py section_lookup.py core.py sample.pdf sample-parts.json results.csv annual-results.csv v3-development.csv v3-holdout.csv accuracy-results.csv ./
ENV HOME=/tmp
USER 10001
EXPOSE 8501
CMD ["python","-m","streamlit","run","demo.py","--server.address=0.0.0.0","--server.port=8501"]
