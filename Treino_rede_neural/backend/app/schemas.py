from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


ColumnRole = Literal["ignore", "input", "output"]
OutputTask = Literal["classification", "regression"]
ActivationName = Literal["relu", "tanh", "sigmoid", "linear"]
OptimizerName = Literal["gd", "momentum", "adam"]
RegressionLossName = Literal["mse", "mae"]
ClassificationLossName = Literal["binary_cross_entropy", "cross_entropy"]
TrainingStatus = Literal["idle", "running", "paused", "stopped", "completed", "error"]


class ColumnInfo(BaseModel):
    name: str
    inferred_type: str
    sample_values: list[Any]


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    filename: str
    rows: list[dict[str, Any]]
    columns: list[ColumnInfo]
    row_count: int
    source: Literal["upload", "demo"]


class DemoDatasetInfo(BaseModel):
    demo_id: str
    name: str
    description: str
    filename: str
    tasks: list[str]


class ColumnSelection(BaseModel):
    name: str
    role: ColumnRole
    task: OutputTask | None = None

    @model_validator(mode="after")
    def validate_task(self) -> "ColumnSelection":
        if self.role == "output" and self.task is None:
            raise ValueError("Colunas de saída precisam informar o tipo da tarefa.")
        if self.role != "output":
            self.task = None
        return self


class LayerSpec(BaseModel):
    units: int = Field(ge=1, le=256)
    activation: ActivationName


class NetworkConfig(BaseModel):
    hidden_layers: list[LayerSpec] = Field(default_factory=list)


class OutputSpec(BaseModel):
    name: str
    task: OutputTask
    output_dim: int
    classes: list[str] | None = None
    default_loss: str


class ProjectConfigureRequest(BaseModel):
    dataset_id: str
    columns: list[ColumnSelection]
    network: NetworkConfig


class ProjectSummary(BaseModel):
    project_id: str
    dataset_id: str | None = None
    name: str
    ready_for_training: bool
    trained: bool
    input_columns: list[str]
    outputs: list[OutputSpec]
    network: NetworkConfig
    normalizations: dict[str, dict[str, float]]
    source_filename: str | None = None


class TrainingStartRequest(BaseModel):
    project_id: str
    optimizer: OptimizerName
    iterations: int = Field(ge=1, le=20_000)
    learning_rate: float = Field(gt=0, le=10.0)
    beta: float = Field(default=0.9, gt=0, lt=1.0)
    beta1: float = Field(default=0.9, gt=0, lt=1.0)
    beta2: float = Field(default=0.999, gt=0, lt=1.0)
    epsilon: float = Field(default=1e-8, gt=0)
    losses: dict[str, str]
    train_ratio: float = Field(default=0.8, ge=0.1, le=0.99)


class TrainingControlRequest(BaseModel):
    action: Literal["pause", "resume", "stop"]


class MetricValue(BaseModel):
    label: str
    value: float


class TrainingSnapshot(BaseModel):
    session_id: str
    project_id: str
    status: TrainingStatus
    current_iteration: int
    total_iterations: int
    total_loss_history: list[float]
    loss_history_by_output: dict[str, list[float]]
    val_total_loss_history: list[float] = Field(default_factory=list)
    val_loss_history_by_output: dict[str, list[float]] = Field(default_factory=dict)
    best_iteration: int | None = None
    best_val_metric: float | None = None
    metrics: dict[str, MetricValue]
    optimizer: OptimizerName
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_message: str | None = None


class TrainingEvent(BaseModel):
    event: str
    snapshot: TrainingSnapshot


class PredictionCell(BaseModel):
    output_name: str
    display_value: str
    raw_value: float | list[float]


class InferenceRequest(BaseModel):
    project_id: str
    rows: list[dict[str, Any]]
    expected_columns: list[str] = Field(default_factory=list)


class InferenceRowResult(BaseModel):
    input_row: dict[str, Any]
    predictions: dict[str, PredictionCell]


class InferenceMetrics(BaseModel):
    summary: dict[str, float]
    by_output: dict[str, dict[str, float]]


class InferenceResponse(BaseModel):
    rows: list[InferenceRowResult]
    metrics: InferenceMetrics | None = None


class ModelImportResponse(BaseModel):
    project: ProjectSummary

