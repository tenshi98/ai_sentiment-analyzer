"""Lógica de dominio: Análisis de sentimientos asistido por IA local (DeepSeek)."""
from server.services.ollama import OllamaClient


class SentimentService:
    """Servicio que construye el prompt y delega la generación en Ollama."""

    FALLBACK = "No sentiment detected."

    def __init__(self, client: OllamaClient) -> None:
        """Guarda el cliente de Ollama inyectado.

        :param client: Cliente configurado para el modelo local.
        :type client: server.services.ollama.OllamaClient
        """
        self._client = client

    def analyze(self, text: str, language: str = "English") -> str:
        """Construye el prompt de dominio y devuelve el texto generado.

        :returns: Respuesta del modelo o el texto de reserva.
        :rtype: str
        """
        full_prompt = (
            f"Classify the sentiment of this text (in {language}) as Positive, "
            f"Negative, or Neutral:\n\n{text}"
        )
        return self._client.generate(full_prompt, self.FALLBACK)
