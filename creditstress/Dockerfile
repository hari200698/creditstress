FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY risk.py serve.py ./
ENV BIND=0.0.0.0
USER 65534
ENTRYPOINT ["python","serve.py","/model"]
