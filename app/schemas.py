"""FastAPI 请求模型与 OpenAPI 示例。"""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from .labels import normalize_label


class EntryIn(BaseModel):
    """清单中的一张 PNG：本地路径 + 完好/破损标签（清单本身有序）。"""

    path: str = Field(..., min_length=1, description="容器/运行环境内可访问的本地 PNG 绝对或相对路径")
    label: Union[str, int, bool] = Field(
        ...,
        description="标签：intact/完好/0=完好，broken/破损/1=破损",
        examples=["intact", "broken", "完好", "破损", 0, 1],
    )

    @field_validator("label")
    @classmethod
    def _normalize_label(cls, value: Any) -> int:
        return normalize_label(value)


class ManifestIn(BaseModel):
    """一份有序 PNG 清单（一个 CPU 工位读一份）。"""

    name: str = Field("station", description="工位/清单名称，例如 station_a")
    entries: list[EntryIn] = Field(..., min_length=1, description="按取样顺序排列的 PNG 条目")


class FaultIn(BaseModel):
    """工位中断故障注入（内置中断样例与手工演练使用）。

    故障在第 ``at_attempt`` 次步尝试、且 ``station`` 号工位处理批次时触发。
    失败的步不提交任何状态；默认只触发一次（fire_once=true），
    因此回滚后重试原步即可成功。
    """

    station: int = Field(..., ge=0, le=1, description="注入中断的工位：0=station_a，1=station_b")
    at_attempt: Optional[int] = Field(
        None, ge=1, description="在第几次步尝试时触发；省略=下一次尝试（当前已提交步数+1）"
    )
    reason: Optional[str] = Field(None, description="中断原因说明")
    fire_once: bool = Field(True, description="是否只触发一次（重试时不再中断）")


class SessionCreate(BaseModel):
    """创建训练会话：必须恰好提供两份有序清单。

    推荐写法 ``manifests: [清单A, 清单B]``；也兼容 ``station_a`` / ``station_b``。
    """

    manifests: Optional[list[ManifestIn]] = Field(
        None, min_length=2, max_length=2, description="两份有序本地 PNG 清单，顺序对应工位 0/1"
    )
    station_a: Optional[ManifestIn] = Field(None, description="工位 A 的清单（与 station_b 成对）")
    station_b: Optional[ManifestIn] = Field(None, description="工位 B 的清单（与 station_a 成对）")

    batch_cap: int = Field(
        4, ge=1, le=256, description="每个工位每步按相同上限最多取多少条清单条目（坏图占位）"
    )
    learning_rate: float = Field(1.0, gt=0.0, le=10.0, description="逻辑回归梯度下降学习率")
    fault: Optional[FaultIn] = Field(None, description="可选：创建时即预置一次工位中断")
    name: Optional[str] = Field(None, description="会话备注名")

    @model_validator(mode="after")
    def _resolve_manifests(self) -> "SessionCreate":
        if self.station_a is not None or self.station_b is not None:
            if self.manifests is not None:
                raise ValueError("manifests 与 station_a/station_b 二选一，不要同时提供")
            if self.station_a is None or self.station_b is None:
                raise ValueError("使用 station_a/station_b 时必须同时提供两份清单")
            self.manifests = [self.station_a, self.station_b]
        if self.manifests is None or len(self.manifests) != 2:
            raise ValueError("必须提供恰好两份清单：manifests=[工位A清单, 工位B清单]")
        return self


class RunRequest(BaseModel):
    max_steps: int = Field(1000, ge=1, le=10000, description="本次最多连续执行多少步")


class ArmFaultRequest(BaseModel):
    station: int = Field(..., ge=0, le=1, description="要注入中断的工位：0 或 1")
    at_attempt: Optional[int] = Field(None, ge=1, description="第几次步尝试触发；省略=下一步")
    reason: Optional[str] = None
    fire_once: bool = True


class InterruptRequest(BaseModel):
    station: Optional[int] = Field(
        1, ge=0, le=1, description="模拟哪个工位中断，默认工位 1（station_b）"
    )
    reason: Optional[str] = Field("通过 /interrupt 接口注入的工位中断")


class ScenarioOut(BaseModel):
    key: str
    title: str
    description: str
    endpoint: str
