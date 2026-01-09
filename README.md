# API LSTM - Previsão de Preços de Ações

## 🚀 Como usar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Treinar o modelo

```bash
python modelo_lstm.py
```

- Baixa dados históricos da AAPL (2018-2024)
- Treina LSTM com 20 épocas
- Salva em `modelos/`

### 3. Iniciar API

```bash
uvicorn api:app --reload
```

- **URL**: http://localhost:8000
- **Docs**: http://localhost:8000/docs

### 4. Testar previsão

```bash
curl -X POST "http://localhost:8000/prever" \
  -H "Content-Type: application/json" \
  -d '{
    "simbolo": "AAPL",
    "historico_fechamentos": [150.5,151.2,149.8,150.1,151.0,152.3,153.1,154.0,153.5,154.2,155.0,155.5,156.1,156.8,157.3,157.9,158.4,158.9,159.2,159.8,160.1,160.5,161.0,161.3,161.7,162.0,162.4,162.9,163.2,163.8],
    "dias_futuros": 3
  }'
```

**Resposta esperada:**

```json
{
  "simbolo": "AAPL",
  "precos_previstos": [164.23, 164.9, 165.31],
  "dias_previstos": 3,
  "timestamp": "2026-01-09T11:29:00"
}
```

### 5. Monitoramento

```bash
curl "http://localhost:8000/health"
```

**Resposta:**

```json
{
  "status": "ok",
  "cpu_percent": 3.5,
  "memoria_mb": 210.4,
  "mae": 2.45,
  "rmse": 3.12,
  "mape": 0.0135,
  "timestamp": "2026-01-09T11:30:00"
}
```

---

## 📁 Estrutura do projeto

```
projeto/
├── modelo_lstm.py     # LSTM + yfinance + treinamento
├── main_api.py            # FastAPI + endpoints
├── schemas.py        # Pydantic models
├── requirements.txt  # Dependências
├── Dockerfile        # Deploy Docker
└── modelos/          # Arquivos salvos (.h5, .pkl, .json)
```

---

## 🔧 Endpoints da API

| Método | Endpoint  | Descrição                  |
| ------ | --------- | -------------------------- |
| `GET`  | `/`       | Informações da API         |
| `GET`  | `/health` | Saúde + métricas do modelo |
| `POST` | `/prever` | Previsão (1 ou N dias)     |

---

## 📦 Docker (para deploy)

```bash
# 1. Build da imagem
docker build -t api-lstm .

# 2. Rodar (persiste modelos)
docker run -p 8000:8000 -v $(pwd)/modelos:/app/modelos api-lstm
```

---

## ⚙️ Configurações do modelo

```
Otimizador: Adam (lr=0.001)
Janela temporal: 30 dias
Épocas: 20
Batch size: 32
Loss: Mean Squared Error (MSE)
Métricas: MAE, RMSE, MAPE
```
