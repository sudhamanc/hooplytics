# Hooplytics backend (FastAPI + MCP server + PyTorch classifier) for AWS Lambda.
# Build from the repository root:  docker build -f deploy/backend/Dockerfile .
#
# The AWS Lambda Web Adapter runs the unmodified FastAPI app under uvicorn and
# translates Lambda function URL events into HTTP requests.
FROM public.ecr.aws/docker/library/python:3.13-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/ \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp

WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY deploy/backend/requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt

COPY backend/main.py backend/json_sanitizer.py backend/auth.py backend/
COPY mcp-server/nba_server.py mcp-server/espn_client.py mcp-server/
COPY classification/__init__.py classification/player_classifier_model.py classification/
COPY data/scaler_params.json data/
COPY data/models/player_classifier.pth data/models/

WORKDIR /app/backend
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
