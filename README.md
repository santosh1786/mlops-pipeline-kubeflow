# Mlops Pipeline Kubeflow

End-to-end MLOps pipeline with CI/CD and model monitoring

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- Kubeflow-based model serving
- Docker containerized deployment
- Health check and prediction endpoints
- CI/CD ready

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
