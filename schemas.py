from pydantic import BaseModel
from typing import List, Optional

# O que é solicitado pela API
class RequisicaoPrevisao(BaseModel):
    simbolo: str = "AAPL"
    historico_fechamentos: List[float]
    dias_futuros: int = 1  # se não informar, prevê só o próximo dia

# O que a API responde para o usuário
class RespostaPrevisao(BaseModel):
    simbolo: str
    precos_previstos: List[float]
    dias_previstos: int
    timestamp: str


# Saúde da API e algumas descrições para monitoramento do modelo também.
class RespostaSaude(BaseModel):
    status: str
    cpu_percent: float
    memoria_mb: float
    # Parâmetros de desempenho
    mae: Optional[float] = None
    rmse: Optional[float] = None
    mape: Optional[float] = None
    timestamp: str
