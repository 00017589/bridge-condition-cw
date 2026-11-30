# Reproducible container for the notebook and the Streamlit app (Python 3.12).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /project

# Install the exact, hash-verified dependency lock first (cached layer)
COPY requirements.txt .
RUN pip install --require-hashes -r requirements.txt

COPY . .

EXPOSE 8501 8888
# Default: run the web app.  For the notebook, override the command (see README).
CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
