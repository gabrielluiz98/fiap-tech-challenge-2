from fastapi import FastAPI, HTTPException
from modelo_lstm import ModeloLSTMAcoes
from schemas import RequisicaoPrevisao, RespostaPrevisao, RespostaSaude
import psutil
import os
from datetime import datetime
from contextlib import asynccontextmanager

app = FastAPI(
    title="API LSTM - Previsão de Ações",
    description="API para prever valor de fechamento de ações usando LSTM.",
    version="0.0.1"
)

# Instância única do modelo
modelo = ModeloLSTMAcoes(simbolo="AAPL", janela=30)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Código que roda na inicialização da API
    modelo.carregar()
    yield

@app.get("/", summary="Informações da API")
def raiz():
    return {
        "mensagem": "API LSTM para previsão de ações",
        "modelo": "LSTM com 1 camada",
        "simbolo_padrao": modelo.simbolo
    }


@app.get("/health", response_model=RespostaSaude, summary="Verifica saúde da API e métricas do modelo")
def health():
    processo = psutil.Process(os.getpid())
    memoria_mb = processo.memory_info().rss / (1024 * 1024)
    cpu_percent = processo.cpu_percent(interval=0.1)

    # Métricas de desempenho do modelo
    mae = modelo.metricas.get("mae")
    rmse = modelo.metricas.get("rmse")
    mape = modelo.metricas.get("mape")

    return RespostaSaude(
        status="ok",
        cpu_percent=cpu_percent,
        memoria_mb=memoria_mb,
        mae=mae,
        rmse=rmse,
        mape=mape,
        timestamp=datetime.now().isoformat()
    )



@app.post("/prever", response_model=RespostaPrevisao, summary="Prevê próximos fechamentos")
def prever(req: RequisicaoPrevisao):
    if req.simbolo.upper() != modelo.simbolo.upper():
        raise HTTPException(
            status_code=400,
            detail=f"Esta API está configurada para o símbolo {modelo.simbolo}."
        )

    if not modelo.model:
        raise HTTPException(
            status_code=500,
            detail="Modelo não carregado. Treine e salve o modelo antes de usar a API."
        )

    if len(req.historico_fechamentos) < modelo.janela:
        raise HTTPException(
            status_code=400,
            detail=f"É necessário enviar pelo menos {modelo.janela} preços de fechamento."
        )

    # Verifica quantos dias_futuros vai ser feito a previsão e toma uma ação de acordo com isso.
    if req.dias_futuros <= 1:
        preco = modelo.prever_proximo(req.historico_fechamentos)
        if preco is None:
            raise HTTPException(status_code=500, detail="Erro ao calcular previsão.")
        precos_previstos = [preco]
    else:
        precos_previstos = modelo.prever_varios_dias(
            req.historico_fechamentos,
            dias_futuros=req.dias_futuros
        )
        if precos_previstos is None:
            raise HTTPException(status_code=500, detail="Erro ao calcular previsões.")

    return RespostaPrevisao(
        simbolo=req.simbolo.upper(),
        precos_previstos=precos_previstos,
        dias_previstos=len(precos_previstos),
        timestamp=datetime.now().isoformat()
    )
