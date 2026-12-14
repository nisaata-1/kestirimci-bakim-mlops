from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class MakineVerisi(BaseModel):
    """/predict endpoint'ine gelen tek bir makine ölçümü."""

    type: Literal["L", "M", "H"] = Field(
        description="Ürün kalite tipi: L (düşük), M (orta), H (yüksek)"
    )
    air_temperature: float = Field(gt=250, lt=350, description="Hava sıcaklığı [K]")
    process_temperature: float = Field(gt=250, lt=350, description="İşlem sıcaklığı [K]")
    rotational_speed: int = Field(gt=0, lt=5000, description="Devir hızı [rpm]")
    torque: float = Field(ge=0, lt=200, description="Tork [Nm]")
    tool_wear: int = Field(ge=0, lt=500, description="Takım aşınması [dk]")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "type": "M",
                    "air_temperature": 298.1,
                    "process_temperature": 308.6,
                    "rotational_speed": 1551,
                    "torque": 42.8,
                    "tool_wear": 0,
                }
            ]
        }
    )


class TahminSonucu(BaseModel):
    """/predict endpoint'inin döndürdüğü cevap."""

    ariza_tahmini: int = Field(description="0 = normal, 1 = arıza riski")
    ariza_olasiligi: float = Field(description="Modelin arıza için verdiği olasılık (0-1)")
    mesaj: str
    model_versiyonu: str