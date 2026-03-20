from __future__ import annotations

from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .datasets import (
    dataframe_columns,
    dataframe_preview,
    decode_predictions,
    inference_metrics,
    normalize_rows,
    prepare_project_from_dataframe,
)
from .schemas import (
    DatasetPreviewResponse,
    InferenceRequest,
    InferenceResponse,
    InferenceRowResult,
    ModelImportResponse,
    ProjectConfigureRequest,
    ProjectSummary,
    TrainingControlRequest,
    TrainingStartRequest,
)
from .storage import AppStorage
from .training import TrainingManager


app = FastAPI(title="Treinador Didático de MLP", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

storage = AppStorage()
training_manager = TrainingManager(storage)


def bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/projects/active", response_model=ProjectSummary | None)
def get_active_project() -> ProjectSummary | None:
    if storage.active_project is None:
        return None
    return storage.active_project.summary()


@app.get("/api/datasets/demos")
def list_demo_datasets() -> list[dict]:
    return [item.model_dump() for item in storage.list_demo_datasets()]


@app.post("/api/datasets/demos/{demo_id}", response_model=DatasetPreviewResponse)
def load_demo_dataset(demo_id: str) -> DatasetPreviewResponse:
    if demo_id not in {item.demo_id for item in storage.list_demo_datasets()}:
        raise bad_request("Dataset de demonstração não encontrado.")
    record = storage.register_demo_dataset(demo_id)
    df = storage.load_dataframe(record.dataset_id)
    return DatasetPreviewResponse(
        dataset_id=record.dataset_id,
        filename=record.filename,
        rows=dataframe_preview(df),
        columns=dataframe_columns(df),
        row_count=len(df),
        source="demo",
    )


@app.post("/api/datasets/upload", response_model=DatasetPreviewResponse)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetPreviewResponse:
    filename = file.filename or "dataset.csv"
    if filename.lower().endswith(".numbers"):
        raise bad_request("Arquivos Numbers ainda não são suportados. Use CSV ou XLSX.")
    if not filename.lower().endswith((".csv", ".xlsx", ".xls")):
        raise bad_request("Formato inválido. Use um arquivo CSV ou XLSX.")
    record = storage.save_upload(filename, await file.read())
    try:
        df = storage.load_dataframe(record.dataset_id)
    except Exception as exc:
        raise bad_request(str(exc)) from exc
    return DatasetPreviewResponse(
        dataset_id=record.dataset_id,
        filename=record.filename,
        rows=dataframe_preview(df),
        columns=dataframe_columns(df),
        row_count=len(df),
        source="upload",
    )


@app.post("/api/projects/configure", response_model=ProjectSummary)
def configure_project(request: ProjectConfigureRequest) -> ProjectSummary:
    try:
        df = storage.load_dataframe(request.dataset_id)
        project = prepare_project_from_dataframe(
            df=df,
            dataset_id=request.dataset_id,
            source_filename=storage.datasets[request.dataset_id].filename,
            columns=request.columns,
            network=request.network,
        )
        return storage.set_active_project(project)
    except Exception as exc:
        raise bad_request(str(exc)) from exc


@app.post("/api/projects/reset-weights", response_model=ProjectSummary)
def reset_weights() -> ProjectSummary:
    project = storage.active_project
    if project is None:
        raise bad_request("Nenhum projeto ativo para resetar.")
    project.model.reset_weights()
    project.trained = False
    storage.persist_active_project()
    return project.summary()


@app.post("/api/training/start")
async def start_training(request: TrainingStartRequest) -> dict:
    project = storage.active_project
    if project is None:
        raise bad_request("Nenhum projeto configurado.")
    valid_losses = {output.name: output.default_loss for output in project.outputs}
    for output in project.outputs:
        loss_name = request.losses.get(output.name)
        if loss_name is None:
            raise bad_request(f"Defina a função de perda para a saída '{output.name}'.")
        if output.task == "regression" and loss_name not in {"mse", "mae"}:
            raise bad_request(f"Perda inválida para a saída de regressão '{output.name}'.")
        if output.task == "classification":
            allowed = {"binary_cross_entropy"} if output.output_dim == 1 else {"cross_entropy"}
            if loss_name not in allowed:
                raise bad_request(f"Perda inválida para a saída de classificação '{output.name}'.")

    try:
        session = await training_manager.start_training(request)
    except Exception as exc:
        raise bad_request(str(exc)) from exc

    return {"session_id": session.session_id, "snapshot": session.snapshot().model_dump(mode="json")}


@app.post("/api/training/control/{session_id}")
async def control_training(session_id: str, request: TrainingControlRequest) -> dict:
    try:
        session = await training_manager.control(session_id, request.action)
    except Exception as exc:
        raise bad_request(str(exc)) from exc
    return session.snapshot().model_dump(mode="json")


@app.get("/api/training/status/{session_id}")
def training_status(session_id: str) -> dict:
    try:
        return training_manager.get_snapshot(session_id).model_dump(mode="json")
    except Exception as exc:
        raise bad_request(str(exc)) from exc


@app.websocket("/api/training/ws/{session_id}")
async def training_ws(session_id: str, websocket: WebSocket) -> None:
    try:
        await training_manager.connect(session_id, websocket)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        training_manager.disconnect(session_id, websocket)
    except Exception:
        training_manager.disconnect(session_id, websocket)
        await websocket.close()


@app.post("/api/model/export")
def export_model() -> StreamingResponse:
    try:
        filename, content = storage.export_active_project()
    except Exception as exc:
        raise bad_request(str(exc)) from exc

    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return StreamingResponse(BytesIO(content), media_type="application/zip", headers=headers)


@app.post("/api/model/import", response_model=ModelImportResponse)
async def import_model(file: UploadFile = File(...)) -> ModelImportResponse:
    try:
        project = storage.import_project_archive(await file.read())
    except Exception as exc:
        raise bad_request(f"Falha ao importar o modelo: {exc}") from exc
    return ModelImportResponse(project=project.summary())


@app.post("/api/inference/run", response_model=InferenceResponse)
def run_inference(request: InferenceRequest) -> InferenceResponse:
    project = storage.active_project
    if project is None or project.project_id != request.project_id:
        raise bad_request("Projeto ativo não encontrado.")
    try:
        x = normalize_rows(request.rows, project.input_columns, project.normalizations)
        predictions = project.model.predict(x)
        decoded = decode_predictions(project, predictions)
        metrics_payload = inference_metrics(project, predictions, request.rows, request.expected_columns)
        rows = [
            InferenceRowResult(input_row=row, predictions=decoded[index])
            for index, row in enumerate(request.rows)
        ]
        return InferenceResponse(rows=rows, metrics=metrics_payload)
    except Exception as exc:
        raise bad_request(str(exc)) from exc
