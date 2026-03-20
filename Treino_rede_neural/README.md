# Treinador Didático de MLP com NumPy

Aplicação web local para demonstrar treinamento de redes neurais MLP com:

- Gradiente Descendente
- Momentum
- Adam

## Estrutura

- `frontend/`: interface React + Vite
- `backend/`: API FastAPI + motor NumPy
- `data/`: datasets de demonstração

## Como rodar

Backend:

```bash
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Abra:

- [http://127.0.0.1:5173](http://127.0.0.1:5173)

## Datasets de demonstração

- `data/demo_regressao.csv`
- `data/demo_classificacao_binaria.csv`
- `data/demo_classificacao_multiclasse.csv`

## Observações da v1

- Suporta `CSV` e `XLSX`
- Entradas precisam ser numéricas
- `Numbers` ainda não é suportado
- O treino é `full-batch`
