FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi==0.168.3 "uvicorn[standard]==0.58.0"

COPY src ./src

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]