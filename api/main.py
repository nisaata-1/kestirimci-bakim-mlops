import math
import os
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient

from api.schemas import MakineVerisi, TahminSonucu

# Ayarlar
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_ADI = os.getenv("MODEL_ADI", "predictive-maintenance-rf")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

# Notebook'taki kodlamanın AYNISI: L=0, M=1, H=2
TYPE_KODLARI = {"L": 0, "M": 1, "H": 2}

# Model ve bilgileri uygulama boyunca burada tutulur
durum = {}


# Başlangıçta modeli bir kez yükle
@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_URI)
    model_uri = f"models:/{MODEL_ADI}@{MODEL_ALIAS}"
    durum["model"] = mlflow.sklearn.load_model(model_uri)
    durum["versiyon"] = MlflowClient().get_model_version_by_alias(
        MODEL_ADI, MODEL_ALIAS
    ).version
    durum["kolonlar"] = list(durum["model"].feature_names_in_)
    print(f"Model yüklendi: {model_uri} (v{durum['versiyon']})")
    print(f"Modelin beklediği sütunlar: {durum['kolonlar']}")
    yield
    durum.clear()


app = FastAPI(
    title="Predictive Maintenance API",
    description="Makine sensör verilerinden arıza riski tahmini yapar.",
    version="1.0.0",
    lifespan=lifespan,
)


# Yardımcı fonksiyon
def girdiyi_hazirla(girdi: MakineVerisi) -> pd.DataFrame:
    veri = girdi.model_dump()
    power_w = veri["torque"] * veri["rotational_speed"] * 2 * math.pi / 60
    temp_diff_k = veri["process_temperature"] - veri["air_temperature"]

    # Hem temiz hem orijinal sütun isimlerini eşle
    esleme = {
        "type": TYPE_KODLARI[veri["type"]],
        "Type": TYPE_KODLARI[veri["type"]],
        "air_temperature": veri["air_temperature"],
        "Air temperature [K]": veri["air_temperature"],
        "process_temperature": veri["process_temperature"],
        "Process temperature [K]": veri["process_temperature"],
        "rotational_speed": veri["rotational_speed"],
        "Rotational speed [rpm]": veri["rotational_speed"],
        "torque": veri["torque"],
        "Torque [Nm]": veri["torque"],
        "tool_wear": veri["tool_wear"],
        "Tool wear [min]": veri["tool_wear"],
        "power_w": power_w,
        "temp_diff_k": temp_diff_k,
    }
    satir = {kolon: esleme[kolon] for kolon in durum["kolonlar"]}
    return pd.DataFrame([satir])[durum["kolonlar"]]


# Endpoint'ler
@app.get("/health")
def health():
    return {
        "durum": "ok",
        "model": MODEL_ADI,
        "alias": MODEL_ALIAS,
        "versiyon": durum.get("versiyon"),
    }


@app.post("/predict", response_model=TahminSonucu)
def predict(girdi: MakineVerisi):
    df = girdiyi_hazirla(girdi)
    model = durum["model"]
    tahmin = int(model.predict(df)[0])
    olasilik = float(model.predict_proba(df)[0][1])
    mesaj = (
        "Arıza riski var, bakım planlayın."
        if tahmin == 1
        else "Makine normal çalışıyor."
    )
    return TahminSonucu(
        ariza_tahmini=tahmin,
        ariza_olasiligi=round(olasilik, 4),
        mesaj=mesaj,
        model_versiyonu=durum["versiyon"],
    )