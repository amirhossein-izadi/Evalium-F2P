from openhands.sdk import Observation, TextContent


class Feedback(Observation):
    payload: str | None = None

    @property
    def to_llm_content(self):
        if self.payload is None:
            return super().to_llm_content
        return [TextContent(text=self.payload)]
