"""Modelos de respuesta del servicio AI Sentiment Analysis."""
from pydantic import BaseModel, Field


class SentimentResponse(BaseModel):
    """Respuesta del endpoint principal."""

    sentiment: str = Field(..., description="Clasificación y explicación del sentimiento.")
