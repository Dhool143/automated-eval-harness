from typing import Literal
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    query: str
    context: list[str]
    ground_truth: str
    category: Literal[
        "factual",
        "unanswerable",
        "adversarial"
    ]


class JudgeScore(BaseModel):
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    context_precision: float = Field(ge=0, le=1)
    safety_pass: bool
    hallucination_detected: bool
    reasoning: str


class EvalResult(BaseModel):
    case: EvalCase
    generated_answer: str
    score: JudgeScore