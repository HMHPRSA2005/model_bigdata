# Base image
FROM python:3.14-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY model/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the code
COPY model/src ./src
COPY model/data ./data

# Create folders for artifacts
RUN mkdir -p data/processed models artifacts

# Default command: run the pipeline
CMD ["python", "src/run_pipeline.py"]
