from typing import List, Optional, Literal, Union

from pydantic import BaseModel, Field, StrictBool, StrictStr

class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = ""
    images: List[str] = Field(default_factory=list)

class ChatRequest(BaseModel):
    model: str = Field(min_length=1)
    messages: List[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    context_window: Literal[4096, 8192, 12288, 14336, 16384, 32768, 65536, 131072] = 16384
    think: Union[StrictBool, StrictStr] = False
    web_search: bool = False
    deep_research: bool = False
    search_provider: Literal["tavily", "vertex", "ddg"] = "ddg"
    tavily_api_key: Optional[str] = None
    system_prompt: Optional[str] = None
    force_cpu: bool = False
    conversation_id: Optional[str] = None

class ModelListResponse(BaseModel):
    models: List[str]

class UnloadModelRequest(BaseModel):
    model: str = Field(min_length=1)

class SpeechRequest(BaseModel):
    model: str = Field(default="gemini-2.5-flash-preview-tts", min_length=1)
    input: str = Field(min_length=1, max_length=4096)
    voice: Optional[str] = "Aoede"
    provider: Literal["kokoro", "vertex", "ollama"] = "vertex"


class TranscribeRequest(BaseModel):
    audio_b64: str = Field(min_length=1)


class SpeechEnqueueRequest(BaseModel):
    stream_id: str = Field(min_length=1, max_length=64)
    text: str = Field(default="", max_length=4096)
    done: bool = False
    model: str = Field(default="gemini-2.5-flash-preview-tts", min_length=1)
    voice: Optional[str] = "af_heart"
    provider: Literal["kokoro", "vertex", "ollama"] = "kokoro"
