from __future__ import annotations

import io
import json
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ACTIVE_PROJECT_JSON, DEMO_DATA_DIR, EXPORTS_DIR, UPLOADS_DIR, ensure_runtime_dirs
from .mlp import DidacticMLP
from .schemas import DemoDatasetInfo, NetworkConfig, OutputSpec, ProjectSummary


@dataclass
class DatasetRecord:
    dataset_id: str
    filename: str
    path: Path
    source: str


@dataclass
class PreparedDataset:
    x_normalized: np.ndarray
    input_columns: list[str]
    output_specs: list[OutputSpec]
    targets: dict[str, np.ndarray]
    target_labels: dict[str, list[str]]
    normalizations: dict[str, dict[str, float]]
    dataset_id: str
    source_filename: str


@dataclass
class ProjectArtifact:
    project_id: str
    name: str
    network: NetworkConfig
    prepared_dataset: PreparedDataset | None
    model: DidacticMLP
    outputs: list[OutputSpec]
    input_columns: list[str]
    normalizations: dict[str, dict[str, float]]
    source_filename: str | None
    trained: bool = False

    def summary(self) -> ProjectSummary:
        return ProjectSummary(
            project_id=self.project_id,
            dataset_id=self.prepared_dataset.dataset_id if self.prepared_dataset else None,
            name=self.name,
            ready_for_training=self.prepared_dataset is not None,
            trained=self.trained,
            input_columns=self.input_columns,
            outputs=self.outputs,
            network=self.network,
            normalizations=self.normalizations,
            source_filename=self.source_filename,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "network": self.network.model_dump(),
            "outputs": [output.model_dump() for output in self.outputs],
            "input_columns": self.input_columns,
            "normalizations": self.normalizations,
            "source_filename": self.source_filename,
            "trained": self.trained,
            "dataset_id": self.prepared_dataset.dataset_id if self.prepared_dataset else None,
        }


@dataclass
class AppStorage:
    datasets: dict[str, DatasetRecord] = field(default_factory=dict)
    active_project: ProjectArtifact | None = None

    def __post_init__(self) -> None:
        ensure_runtime_dirs()
        self.demo_datasets: dict[str, DemoDatasetInfo] = {
            "regressao": DemoDatasetInfo(
                demo_id="regressao",
                name="Nota Final do Aluno",
                description=(
                    "Prevê a nota final (0–10) com base em hábitos de estudo. "
                    "600 amostras com relação não-linear: retorno decrescente nas horas de estudo "
                    "e curva de sino para horas de sono (ótimo ~7,5 h)."
                ),
                filename="demo_regressao.csv",
                tasks=["regressão"],
            ),
            "classificacao_binaria": DemoDatasetInfo(
                demo_id="classificacao_binaria",
                name="Aprovação de Empréstimo",
                description=(
                    "Classifica se um pedido de empréstimo bancário deve ser aprovado. "
                    "600 amostras com fronteira de decisão não-linear: renda, score de crédito, "
                    "valor solicitado e dívidas ativas interagem de forma complexa."
                ),
                filename="demo_classificacao_binaria.csv",
                tasks=["classificação binária"],
            ),
            "classificacao_multiclasse": DemoDatasetInfo(
                demo_id="classificacao_multiclasse",
                name="Qualidade de Vinho Tinto",
                description=(
                    "Classifica a qualidade de vinhos em ruim / regular / bom. "
                    "600 amostras com 3 classes balanceadas (200 cada). "
                    "Inspirado no dataset clássico de Wine Quality da UCI."
                ),
                filename="demo_classificacao_multiclasse.csv",
                tasks=["classificação multiclasse"],
            ),
        }
        self._restore_active_project()

    def _restore_active_project(self) -> None:
        if not ACTIVE_PROJECT_JSON.exists():
            return
        metadata = json.loads(ACTIVE_PROJECT_JSON.read_text(encoding="utf-8"))
        network = NetworkConfig.model_validate(metadata["network"])
        outputs = [OutputSpec.model_validate(item) for item in metadata["outputs"]]
        model = DidacticMLP(
            input_dim=len(metadata["input_columns"]),
            hidden_layers=network.hidden_layers,
            outputs=outputs,
        )
        weights_path = Path(metadata["weights_path"])
        if weights_path.exists():
            arrays = np.load(weights_path, allow_pickle=True)
            model.load_arrays({key: arrays[key] for key in arrays.files})

        self.active_project = ProjectArtifact(
            project_id=metadata["project_id"],
            name=metadata["name"],
            network=network,
            prepared_dataset=None,
            model=model,
            outputs=outputs,
            input_columns=metadata["input_columns"],
            normalizations=metadata["normalizations"],
            source_filename=metadata.get("source_filename"),
            trained=metadata.get("trained", False),
        )

    def list_demo_datasets(self) -> list[DemoDatasetInfo]:
        return list(self.demo_datasets.values())

    def register_demo_dataset(self, demo_id: str) -> DatasetRecord:
        demo = self.demo_datasets[demo_id]
        dataset_id = str(uuid.uuid4())
        path = DEMO_DATA_DIR / demo.filename
        record = DatasetRecord(dataset_id=dataset_id, filename=demo.filename, path=path, source="demo")
        self.datasets[dataset_id] = record
        return record

    def save_upload(self, filename: str, content: bytes) -> DatasetRecord:
        dataset_id = str(uuid.uuid4())
        suffix = Path(filename).suffix.lower()
        target_path = UPLOADS_DIR / f"{dataset_id}{suffix}"
        target_path.write_bytes(content)
        record = DatasetRecord(dataset_id=dataset_id, filename=filename, path=target_path, source="upload")
        self.datasets[dataset_id] = record
        return record

    def load_dataframe(self, dataset_id: str) -> pd.DataFrame:
        record = self.datasets.get(dataset_id)
        if record is None:
            raise ValueError("Dataset não encontrado.")

        suffix = record.path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(record.path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(record.path)
        raise ValueError("Formato de arquivo não suportado. Use CSV ou XLSX.")

    def set_active_project(self, project: ProjectArtifact) -> ProjectSummary:
        self.active_project = project
        self.persist_active_project()
        return project.summary()

    def persist_active_project(self) -> None:
        if self.active_project is None:
            return

        weights_path = EXPORTS_DIR / f"{self.active_project.project_id}_weights.npz"
        np.savez(weights_path, **self.active_project.model.export_arrays())
        payload = self.active_project.to_metadata()
        payload["weights_path"] = str(weights_path)
        ACTIVE_PROJECT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def export_active_project(self) -> tuple[str, bytes]:
        if self.active_project is None:
            raise ValueError("Nenhum projeto ativo para exportar.")

        metadata = self.active_project.to_metadata()
        weights_bytes = io.BytesIO()
        np.savez(weights_bytes, **self.active_project.model.export_arrays())
        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("project.json", json.dumps(metadata, indent=2, ensure_ascii=False))
            archive.writestr("weights.npz", weights_bytes.getvalue())

        filename = f"{self.active_project.name.replace(' ', '_').lower()}_{self.active_project.project_id[:8]}.zip"
        return filename, archive_buffer.getvalue()

    def import_project_archive(self, archive_bytes: bytes) -> ProjectArtifact:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as archive:
            metadata = json.loads(archive.read("project.json").decode("utf-8"))
            weights_stream = io.BytesIO(archive.read("weights.npz"))
            arrays = np.load(weights_stream, allow_pickle=True)

        network = NetworkConfig.model_validate(metadata["network"])
        outputs = [OutputSpec.model_validate(item) for item in metadata["outputs"]]
        model = DidacticMLP(
            input_dim=len(metadata["input_columns"]),
            hidden_layers=network.hidden_layers,
            outputs=outputs,
        )
        model.load_arrays({key: arrays[key] for key in arrays.files})
        project = ProjectArtifact(
            project_id=metadata["project_id"],
            name=metadata["name"],
            network=network,
            prepared_dataset=None,
            model=model,
            outputs=outputs,
            input_columns=metadata["input_columns"],
            normalizations=metadata["normalizations"],
            source_filename=metadata.get("source_filename"),
            trained=metadata.get("trained", False),
        )
        self.set_active_project(project)
        return project
