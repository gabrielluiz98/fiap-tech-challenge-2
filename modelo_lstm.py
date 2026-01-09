import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import joblib
import os
import json

# Modelo
class ModeloLSTMAcoes:

    def __init__(self, simbolo='AAPL', janela=30):
        # Símbolo da ação (empresa escolhida)
        self.simbolo = simbolo

        # Quantidade de dias passados que o modelo usa como entrada
        self.janela = janela

        # Modelo LSTM será definido depois (lazy)
        self.model = None

        # Scaler para normalizar os preços de fechamento
        self.scaler = MinMaxScaler(feature_range=(0, 1))

        # Métricas para avaliação do modelo
        self.metricas = {
            "mae": None,
            "rmse": None,
            "mape": None
        }

    # Coleta os dados históricos da ação usando yfinance
    def coletar_dados(self, data_inicio='2018-01-01', data_fim='2024-07-20'):
        try:
            print(f"Baixando dados de {self.simbolo} de {data_inicio} até {data_fim}...")
            df = yf.download(self.simbolo, start=data_inicio, end=data_fim)

            # Aqui uso apenas o preço de fechamento, como pedido no enunciado
            fechamentos = df['Close'].values.reshape(-1, 1)

            print(f"Total de registros obtidos: {len(fechamentos)}")
            return fechamentos
        except Exception as e:
            print(f"Erro ao coletar dados: {e}")
            return None

    # Normaliza os dados de fechamento entre 0 e 1
    def normalizar(self, dados):
        try:
            dados_norm = self.scaler.fit_transform(dados)
            return dados_norm
        except Exception as e:
            print(f"Erro ao normalizar dados: {e}")
            return None

    # Cria janelas temporais (sequências) para alimentar o LSTM
    def criar_janelas(self, dados_norm):
        X, y = [], []

        # Para cada posição, pego 'janela' dias passados e o dia seguinte como alvo
        for i in range(self.janela, len(dados_norm)):
            X.append(dados_norm[i-self.janela:i, 0])
            y.append(dados_norm[i, 0])

        X = np.array(X)
        y = np.array(y)

        # Ajusta o formato para [amostras, timesteps, features]
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))

        return X, y

    # Separ os dados em treino e teste (80 / 20)
    def separar_treino_teste(self, X, y, proporcao_treino=0.8):
        tamanho_treino = int(len(X) * proporcao_treino)

        X_treino = X[:tamanho_treino]
        y_treino = y[:tamanho_treino]

        X_teste = X[tamanho_treino:]
        y_teste = y[tamanho_treino:]

        print(f"Amostras treino: {len(X_treino)} | Amostras teste: {len(X_teste)}")

        return X_treino, X_teste, y_treino, y_teste

    # Define um modelo LSTM
    def construir_modelo(self):
        try:
            model = Sequential()
            # Única camada LSTM com 50 neurônios
            model.add(LSTM(50, return_sequences=False, input_shape=(self.janela, 1)))
            model.add(Dense(1))  # Saída: preço previsto do próximo dia

            # Utilizo o otimizador Adam, já que ele pareceu funcionar bem com os preços das ações que tem muitos ruídos.
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

            self.model = model
            print("Modelo LSTM construído com sucesso!")
            return True
        except Exception as e:
            print(f"Erro ao construir modelo: {e}")
            return False

    # Treina o modelo e calcula as métricas
    # Fiz alguns testes e tive um desempenho superior utilizando 20 epochs e também o processo de treinamento é feito de uma maneira bem rápida.
    def treinar(self, X_treino, y_treino, X_teste, y_teste, epocas=20, batch_size=32):
        try:
            print("Iniciando treinamento do modelo LSTM...")

            # Treinamento do modelo
            self.model.fit(
                X_treino,
                y_treino,
                epochs=epocas,
                batch_size=batch_size,
                validation_data=(X_teste, y_teste),
                verbose=1
            )

            # Previsões no conjunto de teste
            y_pred = self.model.predict(X_teste)

            # Desnormaliza para calcular métricas em escala original (R$)
            y_teste_desnorm = self.scaler.inverse_transform(y_teste.reshape(-1, 1))
            y_pred_desnorm = self.scaler.inverse_transform(y_pred)

            mae = mean_absolute_error(y_teste_desnorm, y_pred_desnorm)
            rmse = mean_squared_error(y_teste_desnorm, y_pred_desnorm)
            mape = mean_absolute_percentage_error(y_teste_desnorm, y_pred_desnorm)

            # Salva as métricas
            self.metricas["mae"] = float(mae)
            self.metricas["rmse"] = float(rmse)
            self.metricas["mape"] = float(mape)

            print(f"Treinamento concluído!")
            print(f"MAE  (Mean Absolute Error): {mae:.4f}")
            print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
            print(f"MAPE (Mean Absolute Percentage Error): {mape * 100:.2f}%")

            return True
        except Exception as e:
            print(f"Erro ao treinar modelo: {e}")
            return False

    # Salva o modelo, o scaler e algumas infos em disco
    def salvar(self, pasta_modelos="modelos"):
        try:
            os.makedirs(pasta_modelos, exist_ok=True)

            caminho_modelo = os.path.join(pasta_modelos, f"lstm_{self.simbolo}.h5")
            caminho_scaler = os.path.join(pasta_modelos, f"scaler_{self.simbolo}.pkl")
            caminho_info = os.path.join(pasta_modelos, f"info_{self.simbolo}.json")

            # Salva o modelo Keras
            self.model.save(caminho_modelo)

            # Salva o scaler
            joblib.dump(self.scaler, caminho_scaler)

            # Salva informações adicionais (janela, métricas, etc.)
            info = {
                "simbolo": self.simbolo,
                "janela": self.janela,
                "metricas": self.metricas
            }
            with open(caminho_info, "w") as f:
                json.dump(info, f, indent=4)

            print("Modelo, scaler e informações salvos com sucesso!")
            return True
        except Exception as e:
            print(f"Erro ao salvar modelo: {e}")
            return False

    # Carrega modelo e scaler previamente salvos
    def carregar(self, pasta_modelos="modelos"):
        from tensorflow.keras.models import load_model

        try:
            caminho_modelo = os.path.join(pasta_modelos, f"lstm_{self.simbolo}.h5")
            caminho_scaler = os.path.join(pasta_modelos, f"scaler_{self.simbolo}.pkl")
            caminho_info = os.path.join(pasta_modelos, f"info_{self.simbolo}.json")

            if not os.path.exists(caminho_modelo):
                print("Modelo não encontrado, é necessário treinar primeiro.")
                return False

            self.model = load_model(caminho_modelo)
            self.scaler = joblib.load(caminho_scaler)

            if os.path.exists(caminho_info):
                with open(caminho_info, "r") as f:
                    info = json.load(f)
                    self.janela = info.get("janela", self.janela)
                    self.metricas = info.get("metricas", self.metricas)

            print("Modelo LSTM carregado com sucesso!")
            return True
        except Exception as e:
            print(f"Erro ao carregar modelo: {e}")
            return False

    # Faz previsão do próximo dia, dado um histórico de preços de fechamento
    def prever_proximo(self, historico_fechamentos):
        try:
            # Garante que o histórico tem ao menos 'janela' dias
            if len(historico_fechamentos) < self.janela:
                print(f"É necessário pelo menos {self.janela} pontos no histórico para prever.")
                return None

            # Usa apenas os últimos 'janela' dias
            ultimos = np.array(historico_fechamentos[-self.janela:]).reshape(-1, 1)

            # Normaliza usando o scaler treinado
            ultimos_norm = self.scaler.transform(ultimos)

            # Ajusta formato para LSTM [1, timesteps, features]
            X_input = np.reshape(ultimos_norm, (1, self.janela, 1))

            # Faz a previsão normalizada
            pred_norm = self.model.predict(X_input)

            # Desnormaliza para voltar ao valor real
            pred = self.scaler.inverse_transform(pred_norm)[0][0]

            return float(pred)
        except Exception as e:
            print(f"Erro ao prever próximo valor: {e}")
            return None
        
    # Faz previsão de vários dias à frente
    def prever_varios_dias(self, historico_fechamentos, dias_futuros=5):
        try:
            if len(historico_fechamentos) < self.janela:
                print(f"É necessário pelo menos {self.janela} pontos no histórico para prever.")
                return None

            # Começa com o histórico atual
            serie = list(historico_fechamentos)

            previsoes = []

            for _ in range(dias_futuros):
                # Sempre pega os últimos 'janela' valores da série
                ultimos = np.array(serie[-self.janela:]).reshape(-1, 1)
                ultimos_norm = self.scaler.transform(ultimos)
                X_input = np.reshape(ultimos_norm, (1, self.janela, 1))

                # Predição normalizada
                pred_norm = self.model.predict(X_input)
                # Desnormaliza
                pred = self.scaler.inverse_transform(pred_norm)[0][0]

                # Guarda previsão e adiciona na série para o próximo passo
                previsoes.append(float(pred))
                serie.append(pred)

            return previsoes
        except Exception as e:
            print(f"Erro ao prever vários dias: {e}")
            return None
    


if __name__ == "__main__":
    print("Treinando modelo LSTM para previsão de ações")

    modelo = ModeloLSTMAcoes(simbolo='AAPL', janela=30)

    dados = modelo.coletar_dados('2018-01-01', '2024-07-20')
    if dados is not None:
        dados_norm = modelo.normalizar(dados)
        X, y = modelo.criar_janelas(dados_norm)
        X_tr, X_te, y_tr, y_te = modelo.separar_treino_teste(X, y)
        if modelo.construir_modelo():
            if modelo.treinar(X_tr, y_tr, X_te, y_te, epocas=20, batch_size=32):
                modelo.salvar()
                # Teste rápido de previsão
                proximo = modelo.prever_proximo(dados)
                print(f"Preço previsto para o próximo dia: {proximo:.2f}")

