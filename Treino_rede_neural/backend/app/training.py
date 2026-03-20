from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from fastapi import WebSocket

from .schemas import MetricValue, TrainingSnapshot, TrainingStartRequest
from .storage import AppStorage


@dataclass
class TrainingSession:
    session_id: str
    project_id: str
    optimizer: str
    total_iterations: int
    status: str = "idle"
    current_iteration: int = 0
    total_loss_history: list[float] = field(default_factory=list)
    loss_history_by_output: dict[str, list[float]] = field(default_factory=dict)
    val_total_loss_history: list[float] = field(default_factory=list)
    val_loss_history_by_output: dict[str, list[float]] = field(default_factory=dict)
    best_iteration: int | None = None
    best_val_metric: float | None = None
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_message: str | None = None
    pause_event: asyncio.Event = field(default_factory=asyncio.Event)
    stop_requested: bool = False

    def snapshot(self) -> TrainingSnapshot:
        return TrainingSnapshot(
            session_id=self.session_id,
            project_id=self.project_id,
            status=self.status,
            current_iteration=self.current_iteration,
            total_iterations=self.total_iterations,
            total_loss_history=self.total_loss_history,
            loss_history_by_output=self.loss_history_by_output,
            val_total_loss_history=self.val_total_loss_history,
            val_loss_history_by_output=self.val_loss_history_by_output,
            best_iteration=self.best_iteration,
            best_val_metric=self.best_val_metric,
            metrics=self.metrics,
            optimizer=self.optimizer,
            started_at=self.started_at,
            finished_at=self.finished_at,
            error_message=self.error_message,
        )


class TrainingManager:
    def __init__(self, storage: AppStorage) -> None:
        self.storage = storage
        self.sessions: dict[str, TrainingSession] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.subscribers: dict[str, set[WebSocket]] = {}

    async def start_training(self, request: TrainingStartRequest) -> TrainingSession:
        project = self.storage.active_project
        if project is None or project.project_id != request.project_id:
            raise ValueError("Projeto ativo não encontrado.")
        if project.prepared_dataset is None:
            raise ValueError("Projeto atual não possui dataset preparado para treinamento.")

        session = TrainingSession(
            session_id=str(uuid.uuid4()),
            project_id=request.project_id,
            optimizer=request.optimizer,
            total_iterations=request.iterations,
            status="running",
            started_at=datetime.utcnow(),
        )
        session.pause_event.set()
        session.loss_history_by_output = {output.name: [] for output in project.outputs}
        session.val_loss_history_by_output = {output.name: [] for output in project.outputs}
        self.sessions[session.session_id] = session
        self.tasks[session.session_id] = asyncio.create_task(self._run(session, request))
        return session

    async def control(self, session_id: str, action: str) -> TrainingSession:
        session = self._get_session(session_id)
        if action == "pause" and session.status == "running":
            session.status = "paused"
            session.pause_event.clear()
            await self.broadcast("training_paused", session)
        elif action == "resume" and session.status == "paused":
            session.status = "running"
            session.pause_event.set()
            await self.broadcast("training_resumed", session)
        elif action == "stop" and session.status in {"running", "paused"}:
            session.stop_requested = True
            session.pause_event.set()
        return session

    def get_snapshot(self, session_id: str) -> TrainingSnapshot:
        return self._get_session(session_id).snapshot()

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self.subscribers.setdefault(session_id, set()).add(websocket)
        session = self._get_session(session_id)
        await websocket.send_json({"event": "snapshot", "snapshot": session.snapshot().model_dump(mode="json")})

    def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        if session_id in self.subscribers:
            self.subscribers[session_id].discard(websocket)

    def _get_session(self, session_id: str) -> TrainingSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise ValueError("Sessão de treinamento não encontrada.")
        return session

    async def broadcast(self, event: str, session: TrainingSession) -> None:
        if session.session_id not in self.subscribers:
            return
        payload = {"event": event, "snapshot": session.snapshot().model_dump(mode="json")}
        dead_connections: list[WebSocket] = []
        for websocket in self.subscribers[session.session_id]:
            try:
                await websocket.send_json(payload)
            except Exception:
                dead_connections.append(websocket)
        for websocket in dead_connections:
            self.subscribers[session.session_id].discard(websocket)

    async def _run(self, session: TrainingSession, request: TrainingStartRequest) -> None:
        project = self.storage.active_project
        if project is None or project.prepared_dataset is None:
            session.status = "error"
            session.error_message = "Projeto sem dataset preparado."
            session.finished_at = datetime.utcnow()
            await self.broadcast("training_error", session)
            return

        dataset = project.prepared_dataset
        optimizer_state: dict[str, dict[str, object]] = {}
        loop_start = time.perf_counter()

        # Best-checkpoint state (only used when a validation set exists)
        best_val_loss_so_far = float("inf")
        best_weights: dict[str, "np.ndarray"] | None = None

        # ── Train / validation split ──────────────────────────────────────────
        n_total = len(dataset.x_normalized)
        n_train = max(1, int(n_total * request.train_ratio))
        n_val = n_total - n_train

        x_train = dataset.x_normalized[:n_train]
        x_val = dataset.x_normalized[n_train:] if n_val > 0 else None
        targets_train = {k: v[:n_train] for k, v in dataset.targets.items()}
        targets_val = {k: v[n_train:] for k, v in dataset.targets.items()} if n_val > 0 else None

        await self.broadcast("training_started", session)

        try:
            for iteration in range(1, request.iterations + 1):
                if session.stop_requested:
                    session.status = "stopped"
                    break

                await session.pause_event.wait()

                # ── Forward + backward on training set ───────────────────────
                predictions, cache = project.model.forward(x_train)
                total_loss, loss_by_output, output_grads = project.model.compute_loss_and_gradients(
                    predictions=predictions,
                    targets=targets_train,
                    losses=request.losses,
                )
                gradients = project.model.backward(cache, output_grads)
                project.model.apply_gradients(
                    gradients=gradients,
                    optimizer_state=optimizer_state,
                    optimizer_name=request.optimizer,
                    learning_rate=request.learning_rate,
                    beta=request.beta,
                    beta1=request.beta1,
                    beta2=request.beta2,
                    epsilon=request.epsilon,
                    step=iteration,
                )

                # ── Validation loss (forward only, no gradient update) ────────
                val_total_loss: float | None = None
                val_loss_by_output: dict[str, float] = {}
                if x_val is not None and targets_val is not None:
                    val_preds, _ = project.model.forward(x_val)
                    val_total_loss, val_loss_by_output, _ = project.model.compute_loss_and_gradients(
                        predictions=val_preds,
                        targets=targets_val,
                        losses=request.losses,
                    )

                # ── Metrics on training set ───────────────────────────────────
                updated_predictions = project.model.predict(x_train)
                train_metrics = project.model.metrics(updated_predictions, targets_train)

                # ── Metrics on validation set ─────────────────────────────────
                val_metrics: dict[str, dict[str, float]] = {}
                if x_val is not None and targets_val is not None:
                    val_metrics = project.model.metrics(val_preds, targets_val)

                session.current_iteration = iteration
                session.total_loss_history.append(total_loss)
                for output_name, loss_value in loss_by_output.items():
                    session.loss_history_by_output.setdefault(output_name, []).append(loss_value)

                if val_total_loss is not None:
                    session.val_total_loss_history.append(val_total_loss)
                    for output_name, loss_value in val_loss_by_output.items():
                        session.val_loss_history_by_output.setdefault(output_name, []).append(loss_value)

                    # ── Best-checkpoint ───────────────────────────────────────
                    if val_total_loss < best_val_loss_so_far:
                        best_val_loss_so_far = val_total_loss
                        best_weights = {
                            k: v.copy() for k, v in project.model.parameter_arrays().items()
                        }
                        session.best_iteration = iteration
                        session.best_val_metric = val_total_loss

                elapsed = time.perf_counter() - loop_start
                flat_metrics: dict[str, MetricValue] = {
                    "loss_treino": MetricValue(label="Perda (treino)", value=total_loss),
                    "tempo_segundos": MetricValue(label="Tempo (s)", value=elapsed),
                }
                if val_total_loss is not None:
                    flat_metrics["loss_val"] = MetricValue(label="Perda (validação)", value=val_total_loss)

                for output_name, metric_values in train_metrics.items():
                    for metric_name, metric_value in metric_values.items():
                        kind = "Acurácia" if metric_name == "accuracy" else "MAE"
                        flat_metrics[f"{output_name}_{metric_name}_treino"] = MetricValue(
                            label=f"{output_name} — {kind} (treino)", value=metric_value
                        )

                for output_name, metric_values in val_metrics.items():
                    for metric_name, metric_value in metric_values.items():
                        kind = "Acurácia" if metric_name == "accuracy" else "MAE"
                        flat_metrics[f"{output_name}_{metric_name}_val"] = MetricValue(
                            label=f"{output_name} — {kind} (validação)", value=metric_value
                        )

                session.metrics = flat_metrics
                await self.broadcast("iteration_update", session)
                await asyncio.sleep(0.01)

            # ── Restore best weights before saving ───────────────────────────
            if best_weights is not None:
                for key, param in project.model.parameter_arrays().items():
                    param[:] = best_weights[key]

            if session.status != "stopped":
                session.status = "completed"
                project.trained = True
                self.storage.persist_active_project()
            else:
                self.storage.persist_active_project()
        except Exception as exc:
            session.status = "error"
            session.error_message = str(exc)
            await self.broadcast("training_error", session)
        finally:
            session.finished_at = datetime.utcnow()
            final_event = {
                "completed": "training_completed",
                "stopped": "training_stopped",
                "error": "training_error",
            }.get(session.status, "training_completed")
            await self.broadcast(final_event, session)
