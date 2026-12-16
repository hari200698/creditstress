FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir "numpy>=2,<3" "pandas>=2.2,<4"
COPY risk.py serve.py ./
ENV BIND=0.0.0.0
USER 65534
ENTRYPOINT ["python","serve.py","/model"]
