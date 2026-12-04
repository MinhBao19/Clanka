from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
)


class APIRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )


class StepRequest(APIRequest):

    steps: int = Field(
        default=1,
        ge=1,
        le=10000,
        strict=True,
    )


class ModeRequest(APIRequest):

    mode: Literal[
        "realtime",
        "accelerated",
        "fixed_step",
    ]


class SpeedRequest(APIRequest):

    factor: FiniteFloat = Field(
        gt=0.0,
        le=100.0,
    )


class JointPositionRequest(APIRequest):

    positions: dict[str, FiniteFloat] = Field(
        min_length=1
    )


class ActuatorControlRequest(APIRequest):

    controls: dict[str, FiniteFloat] = Field(
        min_length=1
    )
