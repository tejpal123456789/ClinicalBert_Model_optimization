---
    # Dockerfile (Updated for ClinicalBERT)
    FROM nvidia/cuda:11.8-devel-ubuntu20.04
    
    # Set environment variables
    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV CUDA_VISIBLE_DEVICES=0
    ENV TRANSFORMERS_CACHE=/app/cache/transformers
    ENV HF_HOME=/app/cache/huggingface
    
    # Install system dependencies
    RUN apt-get update && apt-get install -y \
        python3.10 \
        python3.10-dev \
        python3-pip \
        curl \
        git \
        wget \
        build-essential \
        && rm -rf /var/lib/apt/lists/*
    
    # Install uv for fast dependency management
    RUN curl -LsSf https://astral.sh/uv/install.sh | sh
    ENV PATH="/root/.cargo/bin:$PATH"
    
    # Set working directory
    WORKDIR /app
    
    # Copy requirements first for better caching
    COPY requirements.txt pyproject.toml ./
    
    # Install Python dependencies using uv
    RUN uv pip install --system --no-cache-dir -r requirements.txt
    
    # Copy source code
    COPY src/ ./src/
    COPY scripts/ ./scripts/
    
    # Create necessary directories
    RUN mkdir -p /app/results /app/logs /app/models /app/profiles /app/cache/transformers /app/cache/huggingface
    
    # Pre-download ClinicalBERT model to cache
    RUN python3 -c "
    from transformers import AutoTokenizer, AutoModel
    model_name = 'emilyalsentzer/Bio_ClinicalBERT'
    print('Downloading ClinicalBERT model and tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    print('Model cached successfully!')
    "
    
    # Expose ports for TensorBoard
    EXPOSE 6006
    
    # Health check
    HEALTHCHECK --interval=30s --timeout=30s --start-period=120s --retries=3 \
        CMD python3 -c "import torch, transformers; print('GPU Available:', torch.cuda.is_available(), 'Transformers:', transformers.__version__)"
    
    # Default command
    CMD ["python3", "-m", "src.utils.clinicalbert_benchmark_runner"]