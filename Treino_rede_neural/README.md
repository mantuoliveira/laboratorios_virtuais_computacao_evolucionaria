# Treinador Didático de MLP com NumPy

Aplicação web local para demonstrar treinamento de redes neurais MLP diretamente no navegador, sem dependência de frameworks de deep learning. Ideal para uso em laboratórios de Computação Evolucionária e disciplinas afins.

Suporta os otimizadores:

- Gradiente Descendente (GD)
- Momentum
- Adam

---

## Pré-requisitos

| Ferramenta | Versão mínima | Como verificar |
|---|---|---|
| Python | 3.10 | `python3 --version` |
| Node.js | 18 | `node --version` |
| npm | 9 | `npm --version` |

Se algum estiver faltando:

- **Python**: [python.org/downloads](https://www.python.org/downloads/)
- **Node.js + npm**: [nodejs.org](https://nodejs.org/) (o instalador inclui o npm)

---

## Estrutura do projeto

```
Treino_rede_neural/
├── backend/
│   ├── app/          # API FastAPI + motor NumPy
│   └── data/         # uploads, projetos e exportações (gerados em runtime)
├── data/             # datasets de demonstração (CSV)
├── frontend/         # interface React + Vite + TypeScript
└── README.md
```

---

## Instalação

### 1. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd Treino_rede_neural
```

### 2. Configurar o backend (Python)

Crie um ambiente virtual isolado e instale as dependências:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r backend/requirements.txt
```

> **Windows:** substitua `.venv/bin/` por `.venv\Scripts\`.

### 3. Configurar o frontend (Node)

```bash
cd frontend
npm install
cd ..
```

---

## Como rodar

Abra **dois terminais** na raiz do projeto.

**Terminal 1 — backend:**

```bash
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — frontend:**

```bash
cd frontend
npm run dev
```

Acesse no navegador: [http://127.0.0.1:5173](http://127.0.0.1:5173)

> O flag `--reload` faz o backend reiniciar automaticamente ao salvar arquivos Python — útil durante o desenvolvimento.

---

## Datasets de demonstração

Três datasets prontos estão em `data/`:

| Arquivo | Tarefa | Descrição |
|---|---|---|
| `demo_regressao.csv` | Regressão | Predição de nota final a partir de hábitos de estudo |
| `demo_classificacao_binaria.csv` | Classificação binária | Aprovação de crédito (aprovado / reprovado) |
| `demo_classificacao_multiclasse.csv` | Classificação multiclasse | Qualidade de vinho (ruim / regular / bom) |

Todos têm 600 amostras e padrões não-lineares para tornar o treinamento mais interessante.

---

## Uso básico

1. **Dados** — importe um CSV/XLSX ou carregue um dataset de demonstração. Ajuste a proporção treino/validação.
2. **Arquitetura** — defina as camadas ocultas, função de ativação e saídas.
3. **Treinamento** — escolha o otimizador, learning rate e número de iterações. Clique em "Iniciar".
4. **Pesos** — exporte os pesos treinados (ZIP) ou importe pesos de uma sessão anterior.

---

## Observações

- O treinamento é **full-batch** (todas as amostras a cada iteração).
- Os pesos do ponto de **menor perda de validação** são salvos automaticamente ao final.
- Entradas precisam ser **numéricas** — colunas categóricas devem ser codificadas antes de importar.
- Formatos suportados: `CSV` e `XLSX`. Arquivos `.numbers` não são suportados.
