FROM python:3.12-slim
WORKDIR /lab
COPY benchmark.py test_benchmark.py ./
RUN python -m unittest -v
ENTRYPOINT ["python","benchmark.py"]
