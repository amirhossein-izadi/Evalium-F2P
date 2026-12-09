from openhands.sdk import Observation, TextContent


class Feedback(Observation):
    payload: str

    @property
    def to_llm_content(self):
        return [TextContent(text=self.payload)]
