.PHONY: help install train streamlit api test lint format clean

# Default target
help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies and pre-commit hooks"
	@echo "  make train      - Run the ML training pipeline"
	@echo "  make streamlit  - Start the Streamlit frontend"
	@echo "  make api        - Start the FastAPI backend"
	@echo "  make test       - Run the pytest suite with coverage"
	@echo "  make lint       - Run ruff and pyright"
	@echo "  make format     - Run black to format code"
	@echo "  make clean      - Remove __pycache__ and pytest caches"

install:
	pip install -r requirements.txt
	pre-commit install

train:
	python -m src.train_pipeline

streamlit:
	streamlit run app/Home.py

api:
	uvicorn api.main:app --reload

test:
	PYTHONPATH=. pytest --cov=src --cov=api --cov-report=term-missing

lint:
	ruff check src app api tests
	pyright src app api tests

format:
	black src app api tests
	ruff check --fix src app api tests

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
