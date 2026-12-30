FROM python:3.12-slim

WORKDIR /app

RUN python -m pip install --no-cache-dir \
    numpy==2.3.5 \
    Pillow==12.2.0 \
    fastapi \
    uvicorn \
    python-multipart

COPY detect.py .

CMD ["python", "-u", "detect.py"]