FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONHASHSEED=0 MPLBACKEND=Agg
# default: quick reproducible benchmark; results are written to /app/results (mount a volume to keep them)
CMD ["python", "confpark.py", "--episodes", "100", "--cal", "120", "--ml", "--out", "results"]
