from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .mlp import DidacticMLP, sigmoid, softmax
from .schemas import ColumnSelection, ColumnInfo, NetworkConfig, OutputSpec
from .storage import PreparedDataset, ProjectArtifact


def dataframe_preview(df: pd.DataFrame) -> list[dict[str, Any]]:
    preview = df.head(20).copy()
    preview = preview.replace({np.nan: None})
    return preview.to_dict(orient="records")


def dataframe_columns(df: pd.DataFrame) -> list[ColumnInfo]:
    columns: list[ColumnInfo] = []
    for column in df.columns:
        values = df[column].head(5).replace({np.nan: None}).tolist()
        columns.append(
            ColumnInfo(name=str(column), inferred_type=str(df[column].dtype), sample_values=values)
        )
    return columns


def _series_to_float(series: pd.Series, column_name: str) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isnull().any():
        raise ValueError(f"A coluna de entrada '{column_name}' precisa conter apenas valores numéricos.")
    values = numeric.astype(float).to_numpy().reshape(-1, 1)
    if np.isnan(values).any():
        raise ValueError(f"A coluna de entrada '{column_name}' contém valores ausentes.")
    return values


def prepare_project_from_dataframe(
    df: pd.DataFrame,
    dataset_id: str,
    source_filename: str,
    columns: list[ColumnSelection],
    network: NetworkConfig,
) -> ProjectArtifact:
    if df.columns.duplicated().any():
        raise ValueError("O arquivo precisa ter nomes de colunas únicos.")

    selections_by_name = {selection.name: selection for selection in columns}
    missing_columns = [name for name in selections_by_name if name not in df.columns]
    if missing_columns:
        raise ValueError(f"Colunas não encontradas no dataset: {', '.join(missing_columns)}")

    input_columns = [selection.name for selection in columns if selection.role == "input"]
    output_columns = [selection for selection in columns if selection.role == "output"]

    if not input_columns:
        raise ValueError("Selecione pelo menos uma coluna de entrada.")
    if not output_columns:
        raise ValueError("Selecione pelo menos uma coluna de saída.")

    if df[input_columns].isnull().any().any():
        raise ValueError("O dataset contém valores ausentes nas entradas.")

    x_parts = [_series_to_float(df[column], column) for column in input_columns]
    x = np.hstack(x_parts).astype(np.float64)

    means = x.mean(axis=0)
    stds = x.std(axis=0)
    stds[stds == 0.0] = 1.0
    x_normalized = (x - means) / stds

    normalizations = {
        column: {"mean": float(means[index]), "std": float(stds[index])}
        for index, column in enumerate(input_columns)
    }

    targets: dict[str, np.ndarray] = {}
    target_labels: dict[str, list[str]] = {}
    outputs: list[OutputSpec] = []

    for output_column in output_columns:
        series = df[output_column.name]
        if series.isnull().any():
            raise ValueError(f"A coluna de saída '{output_column.name}' contém valores ausentes.")

        if output_column.task == "regression":
            values = pd.to_numeric(series, errors="coerce")
            if values.isnull().any():
                raise ValueError(f"A saída de regressão '{output_column.name}' precisa ser numérica.")
            targets[output_column.name] = values.astype(float).to_numpy().reshape(-1, 1)
            outputs.append(
                OutputSpec(
                    name=output_column.name,
                    task="regression",
                    output_dim=1,
                    default_loss="mse",
                )
            )
            continue

        raw_labels = series.astype(str).tolist()
        classes = list(dict.fromkeys(raw_labels))
        if len(classes) < 2:
            raise ValueError(
                f"A saída de classificação '{output_column.name}' precisa ter pelo menos duas classes."
            )
        target_labels[output_column.name] = classes
        mapping = {label: index for index, label in enumerate(classes)}
        encoded = np.array([mapping[label] for label in raw_labels], dtype=np.int64)

        if len(classes) == 2:
            targets[output_column.name] = encoded.reshape(-1, 1).astype(np.float64)
            outputs.append(
                OutputSpec(
                    name=output_column.name,
                    task="classification",
                    output_dim=1,
                    classes=classes,
                    default_loss="binary_cross_entropy",
                )
            )
        else:
            targets[output_column.name] = encoded
            outputs.append(
                OutputSpec(
                    name=output_column.name,
                    task="classification",
                    output_dim=len(classes),
                    classes=classes,
                    default_loss="cross_entropy",
                )
            )

    model = DidacticMLP(
        input_dim=len(input_columns),
        hidden_layers=network.hidden_layers,
        outputs=outputs,
    )
    prepared_dataset = PreparedDataset(
        x_normalized=x_normalized,
        input_columns=input_columns,
        output_specs=outputs,
        targets=targets,
        target_labels=target_labels,
        normalizations=normalizations,
        dataset_id=dataset_id,
        source_filename=source_filename,
    )
    project_name = source_filename.rsplit(".", 1)[0]
    return ProjectArtifact(
        project_id=dataset_id,
        name=project_name,
        network=network,
        prepared_dataset=prepared_dataset,
        model=model,
        outputs=outputs,
        input_columns=input_columns,
        normalizations=normalizations,
        source_filename=source_filename,
    )


def normalize_rows(rows: list[dict[str, Any]], input_columns: list[str], normalizations: dict[str, dict[str, float]]) -> np.ndarray:
    data = np.zeros((len(rows), len(input_columns)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(input_columns):
            if column not in row:
                raise ValueError(f"Valor ausente para a entrada '{column}'.")
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            if pd.isna(value):
                raise ValueError(f"Entrada inválida para '{column}'. Use um valor numérico.")
            mean = normalizations[column]["mean"]
            std = normalizations[column]["std"] or 1.0
            data[row_index, column_index] = (float(value) - mean) / std
    return data


def decode_predictions(project: ProjectArtifact, predictions: dict[str, np.ndarray]) -> list[dict[str, dict[str, Any]]]:
    decoded_rows: list[dict[str, dict[str, Any]]] = []
    total_rows = next(iter(predictions.values())).shape[0] if predictions else 0

    for row_index in range(total_rows):
        row_result: dict[str, dict[str, Any]] = {}
        for output in project.outputs:
            raw = predictions[output.name][row_index]
            if output.task == "regression":
                value = float(raw.reshape(-1)[0])
                row_result[output.name] = {
                    "output_name": output.name,
                    "display_value": f"{value:.4f}",
                    "raw_value": value,
                }
                continue

            if output.output_dim == 1:
                probability = float(sigmoid(raw.reshape(1, -1))[0, 0])
                class_index = 1 if probability >= 0.5 else 0
                display = output.classes[class_index] if output.classes else str(class_index)
                row_result[output.name] = {
                    "output_name": output.name,
                    "display_value": f"{display} ({probability * 100:.1f}%)",
                    "raw_value": probability,
                }
            else:
                probabilities = softmax(raw.reshape(1, -1))[0]
                class_index = int(np.argmax(probabilities))
                display = output.classes[class_index] if output.classes else str(class_index)
                row_result[output.name] = {
                    "output_name": output.name,
                    "display_value": f"{display} ({probabilities[class_index] * 100:.1f}%)",
                    "raw_value": probabilities.tolist(),
                }
        decoded_rows.append(row_result)

    return decoded_rows


def inference_metrics(
    project: ProjectArtifact,
    predictions: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    expected_columns: list[str],
) -> dict[str, dict[str, float]] | None:
    if not expected_columns:
        return None

    metrics_by_output: dict[str, dict[str, float]] = {}
    summary: dict[str, float] = {}

    for output in project.outputs:
        if output.name not in expected_columns:
            continue
        expected_series = [row.get(output.name) for row in rows]

        if output.task == "regression":
            expected = pd.to_numeric(pd.Series(expected_series), errors="coerce")
            if expected.isnull().any():
                continue
            predicted = predictions[output.name].reshape(-1)
            mae = float(np.mean(np.abs(predicted - expected.to_numpy(dtype=float))))
            metrics_by_output[output.name] = {"mae": mae}
            summary[f"{output.name}_mae"] = mae
            continue

        raw_expected = [str(value) for value in expected_series]
        if output.output_dim == 1:
            predicted_indices = (sigmoid(predictions[output.name]) >= 0.5).astype(int).reshape(-1)
        else:
            predicted_indices = np.argmax(softmax(predictions[output.name]), axis=1)

        if not output.classes:
            continue
        predicted_labels = [output.classes[index] for index in predicted_indices]
        accuracy = float(np.mean(np.array(predicted_labels) == np.array(raw_expected)))
        metrics_by_output[output.name] = {"accuracy": accuracy}
        summary[f"{output.name}_accuracy"] = accuracy

    if not metrics_by_output:
        return None

    return {"summary": summary, "by_output": metrics_by_output}
