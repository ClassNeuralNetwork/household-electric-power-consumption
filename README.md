# ⚡ Projeto: Previsão de Consumo de Energia Elétrica Residencial com GRU e LSTM ⚡
 
## 📚 Objetivo da atividade
 
Projeto desenvolvido para a Unidade 3 da disciplina de Redes Neurais Artificiais, com o tema **Redes Neurais Recorrentes**. São implementadas e comparadas as arquiteturas **GRU** e **LSTM** na previsão de uma série temporal.
 
- **Base de dados:** Individual Household Electric Power Consumption
- **Problema:** Previsão de séries temporais (regressão multivariada, um passo à frente)
- **Modelos implementados:** GRU e LSTM
- **Variável-alvo:** `Global_active_power` (kW)
- **Framework:** TensorFlow/Keras
---
 
## 📝 Visão Geral
 
A partir das **24 horas anteriores**, cada modelo prevê a potência ativa global no intervalo seguinte. O projeto envolve o download dos dados via KaggleHub, reamostragem, interpolação de valores ausentes, engenharia de atributos, padronização, treinamento, avaliação e análise de explicabilidade com **SHAP**.
 
---
 
## 📊 Dataset
 
- **Nome:** Individual Household Electric Power Consumption
- **Fonte original:** UCI Machine Learning Repository (DOI: 10.24432/C58K54)
- **Identificador no KaggleHub:** `uciml/electric-power-consumption-data-set`
- **Arquivo utilizado:** `household_power_consumption.txt`
- **Conteúdo:** 2.075.259 registros por minuto de uma residência em Sceaux (França), de dezembro de 2006 a novembro de 2010

| Variável | Descrição |
|---|---|
| `Global_active_power` | Potência ativa global (kW), **alvo** |
| `Global_reactive_power` | Potência reativa global (kW) |
| `Voltage` | Tensão (V) |
| `Global_intensity` | Intensidade de corrente (A) |
| `Sub_metering_1` | Energia da cozinha (Wh) |
| `Sub_metering_2` | Energia da lavanderia (Wh) |
| `Sub_metering_3` | Energia do aquecedor de água e ar-condicionado (Wh) |
 
---
 
## ⚙️ Pré-processamento
 
1. União de `Date` e `Time` em um índice temporal;
2. Conversão dos valores ausentes (`?`) e das colunas para formato numérico;
3. Reamostragem pela média (`10min` na configuração principal);
4. Interpolação temporal dos intervalos sem medição;
5. Criação de atributos:
   - `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`;
   - defasagens `lag_step`, `lag_24h`, `lag_168h`;
   - estatísticas móveis `roll_mean_24h`, `roll_std_24h`;
6. Divisão **cronológica**: 80% para treinamento e 20% para teste;
7. Padronização com `StandardScaler`, ajustado somente no treinamento;
8. Criação das janelas de 24 horas.
São **16 atributos de entrada**. O próprio `Global_active_power` não entra diretamente; seu histórico aparece nas defasagens e estatísticas móveis.
 
---
 
## 🧠 Modelos
 
As duas redes têm a mesma estrutura, mudando apenas a camada recorrente.
 
```text
Entrada (144 passos x 16 atributos)
   ↓
GRU ou LSTM (128 unidades, retorna sequência)
   ↓
Dropout (0.15)
   ↓
GRU ou LSTM (64 unidades)
   ↓
Dropout (0.15)
   ↓
Dense (32 neurônios, ReLU)
   ↓
Dense (1 neurônio, linear)
   ↓
Potência ativa prevista
```
 
| Modelo | Parâmetros |
|---|---|
| GRU | 95.425 |
| LSTM | 125.761 |
 
### Configurações do treinamento
 
- **Otimizador:** Adam (`learning_rate = 0.001`)
- **Função de perda:** MSE
- **Regularização:** L2 (`5e-5`) e Dropout
- **Épocas:** até 30
- **Batch size:** 64
- **Validação:** 10% finais do treinamento
- **Callback:** `EarlyStopping` (paciência 5, restaura os melhores pesos)
- **Semente:** 42
---
 
## 🧪 Experimentos
 
A janela cobre sempre 24 horas. A resolução é alterada pela variável `RESAMPLE_RULE`.
 
| Resolução | Registros | Janela (passos) |
|---|---|---|
| `1h` | 34.421 | 24 |
| `30min` | 68.841 | 48 |
| `15min` | 137.680 | 96 |
| `10min` | 206.519 | 144 |
 
---
 
## 📈 Resultados
 
Métricas no conjunto de teste: **MAE**, **RMSE** e **R²**.
 
| Resolução | GRU MAE | GRU RMSE | GRU R² | LSTM MAE | LSTM RMSE | LSTM R² |
|---|---|---|---|---|---|---|
| `1h` | 0,3365 | 0,4797 | 0,5621 | 0,3437 | 0,4878 | 0,5473 |
| `30min` | 0,2896 | 0,4505 | 0,6640 | 0,2966 | 0,4562 | 0,6554 |
| `15min` | 0,2224 | 0,3786 | 0,7845 | 0,2309 | 0,3879 | 0,7738 |
| `10min` | **0,1972** | **0,3465** | **0,8273** | 0,2038 | 0,3513 | 0,8224 |
 
MAE e RMSE em kW.
 
> As resoluções não são diretamente equivalentes: com um passo à frente, `10min` prevê os próximos 10 minutos, enquanto `1h` prevê a média da próxima hora.
 
Os valores de `10min` são da execução final dos notebooks. Os de `1h`, `30min` e `15min` são de execuções anteriores.
 
### Execução final (`10min`)
 
| Modelo | MAE | RMSE | R² | Melhor época | Parada |
|---|---|---|---|---|---|
| **GRU** | 0,1975 kW | 0,3472 kW | 0,8266 | 19 | 24 |
| **LSTM** | 0,2038 kW | 0,3513 kW | 0,8224 | 15 | 20 |
 
Janelas utilizadas: 165.071 de treinamento (incluindo a validação) e 41.160 de teste.
 
A GRU teve desempenho ligeiramente superior (MAE cerca de 3% menor), com menos parâmetros. A diferença é pequena e vem de uma única execução de cada modelo. Novos treinamentos podem produzir valores um pouco diferentes.
 
---
 
## 📉 Histórico de Aprendizado
 
O notebook gera dois gráficos:
 
- perda (MSE e regularização) de treinamento e validação por época;
- valores reais e previstos nas primeiras 150 horas avaliadas do teste.
---
 
## 🔎 Explicabilidade com SHAP
 
Foi utilizado o `GradientExplainer`, com as 100 primeiras sequências do treinamento como referência e as 100 primeiras do teste como amostra.
 
Para o gráfico de resumo (`summary_plot`), os valores SHAP e os atributos são agregados pela média ao longo dos 144 passos de cada janela. Cada ponto representa uma sequência: a cor indica o valor médio do atributo e a posição horizontal indica o sentido da contribuição.
 
A análise representa apenas o início do período de teste e não indica causalidade. Como a média ao longo do tempo mantém o sinal, contribuições opostas em passos diferentes podem se cancelar.
 
---
 
## 💾 Modelos salvos
 
```text
modelo_gru_10min.keras
modelo_lstm_10min.keras
```
 
## 🛠️ Tecnologias utilizadas
 
- **Python**
- **TensorFlow/Keras**
- **Pandas e NumPy**
- **Scikit-learn**
- **Matplotlib**
- **SHAP**
- **KaggleHub**
---
 
## 📁 Estrutura do projeto
 
```text
├── GRU/
│   ├── GRU.ipynb
│   └── modelo_gru_10min.keras
├── LSTM/
│   ├── LSTM.ipynb
│   └── modelo_lstm_10min.keras
└── README.md
```

---
 
## 👥 Integrantes do Projeto
 
Estudantes da Universidade Federal Rural do Semi-Árido (UFERSA), Campus Pau dos Ferros.
 
- **Kayc Henderson Morais Leite**
- **Maria Aparecida da Silva**
