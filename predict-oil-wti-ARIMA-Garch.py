
# INSTALAÇÃO (se necessário)

# !pip install yfinance pandas numpy matplotlib statsmodels arch scipy
!pip install arch

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox

from arch import arch_model
from scipy.stats import chi2


# DOWNLOAD DOS DADOS

data = yf.download("CL=F", start="2000-01-01")
preco = data["Close"].dropna()


# TRANSFORMAR PARA MENSAL

preco_mensal = preco.resample("M").last()

plt.figure(figsize=(10,5))
plt.plot(preco_mensal)
plt.title("Preço do Petróleo WTI (Mensal)")
plt.show()


# TESTE ADF

adf_result = adfuller(preco_mensal)
print("\n=== TESTE ADF ===")
print("ADF:", adf_result[0])
print("p-value:", adf_result[1])


# TRANSFORMAÇÕES

preco_log = np.log(preco_mensal)
preco_diff = preco_log.diff().dropna()


# MODELOS

print("\n=== AJUSTANDO MODELOS ===")

arima_model = ARIMA(preco_log, order=(1,1,2)).fit()
sarima_model = ARIMA(preco_log, order=(1,1,2), seasonal_order=(0,0,1,12)).fit()
arma_model = ARIMA(preco_diff, order=(1,0,2)).fit()

ets_model = ExponentialSmoothing(
    preco_log,
    trend="add",
    seasonal="add",
    seasonal_periods=12
).fit()


# AIC / BIC

print("\n=== COMPARAÇÃO AIC/BIC ===")

models = {
    "ARMA": arma_model,
    "ARIMA": arima_model,
    "SARIMA": sarima_model,
    "ETS": ets_model
}

for name, model in models.items():
    print(f"{name} -> AIC: {model.aic:.2f} | BIC: {model.bic:.2f}")


# RESÍDUOS

residuos = arima_model.resid

print("\n=== TESTE LJUNG-BOX ===")
lb_test = acorr_ljungbox(residuos, lags=[20], return_df=True)
print(lb_test)

# TESTE ARCH

print("\n=== TESTE ARCH ===")

res2 = residuos**2
lag = 12

df_arch = pd.concat(
    [res2] + [res2.shift(i) for i in range(1, lag+1)],
    axis=1
).dropna()

y = df_arch.iloc[:, 0]
X = df_arch.iloc[:, 1:]

beta = np.linalg.lstsq(X, y, rcond=None)[0]
y_hat = X @ beta

SSR = np.sum((y_hat - y.mean())**2)
LM = len(y) * (SSR / np.sum((y - y.mean())**2))
p_value = 1 - chi2.cdf(LM, df=lag)

print("ARCH LM:", LM)
print("p-value:", p_value)


# MODELO GARCH

print("\n=== AJUSTANDO GARCH ===")

garch = arch_model(residuos.dropna(), vol="Garch", p=1, q=1)
garch_fit = garch.fit(disp="off")

print(garch_fit.summary())

# PREVISÃO

print("\n=== PREVISÃO 12 MESES ===")

h = 12

# ARIMA
arima_forecast = arima_model.get_forecast(steps=h)
mean_forecast = arima_forecast.predicted_mean

# GARCH
garch_forecast = garch_fit.forecast(horizon=h)
sigma_forecast = np.sqrt(garch_forecast.variance.values[-1,:])

# Intervalos
upper_log = mean_forecast + 1.96 * sigma_forecast
lower_log = mean_forecast - 1.96 * sigma_forecast

mean_price = np.exp(mean_forecast)
upper_price = np.exp(upper_log)
lower_price = np.exp(lower_log)

# Datas futuras
future_dates = pd.date_range(
    start=preco_mensal.index[-1],
    periods=h+1,
    freq="M"
)[1:]

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Mean": mean_price,
    "Upper": upper_price,
    "Lower": lower_price
})

print("\n=== PREVISÃO ===")
print(forecast_df)


# GRÁFICO FINAL

plt.figure(figsize=(12,6))

plt.plot(preco_mensal, label="Histórico", color="black")
plt.plot(forecast_df["Date"], forecast_df["Mean"], color="blue", label="Previsão")
plt.fill_between(
    forecast_df["Date"],
    forecast_df["Lower"],
    forecast_df["Upper"],
    alpha=0.2
)

plt.title("Previsão ARIMA + GARCH - Petróleo WTI")
plt.legend()
plt.show()

import pandas as pd

# Garantir que o índice é datetime
preco.index = pd.to_datetime(preco.index)

# Data atual
hoje = pd.Timestamp.today()

# Filtrar mês atual
mes_atual = preco[
    (preco.index.year == hoje.year) &
    (preco.index.month == hoje.month)
]

# Calcular média até hoje
media_mes_atual = mes_atual.mean()

print("Média do mês atual até hoje:", round(media_mes_atual, 2))
