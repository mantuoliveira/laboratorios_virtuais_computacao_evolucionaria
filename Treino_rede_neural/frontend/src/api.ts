import type {
  DatasetPreviewResponse,
  DemoDatasetInfo,
  InferenceResponse,
  ProjectSummary,
  TrainingSnapshot,
  ColumnSelection,
  NetworkConfig,
  TrainingFormState,
} from './types';

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';

async function parseJsonResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail ?? 'Falha na comunicação com o servidor.');
  }
  return (await response.json()) as T;
}

export async function getActiveProject(): Promise<ProjectSummary | null> {
  const response = await fetch(`${apiBaseUrl}/api/projects/active`);
  return parseJsonResponse<ProjectSummary | null>(response);
}

export async function listDemoDatasets(): Promise<DemoDatasetInfo[]> {
  const response = await fetch(`${apiBaseUrl}/api/datasets/demos`);
  return parseJsonResponse<DemoDatasetInfo[]>(response);
}

export async function loadDemoDataset(demoId: string): Promise<DatasetPreviewResponse> {
  const response = await fetch(`${apiBaseUrl}/api/datasets/demos/${demoId}`, { method: 'POST' });
  return parseJsonResponse<DatasetPreviewResponse>(response);
}

export async function uploadDataset(file: File): Promise<DatasetPreviewResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`${apiBaseUrl}/api/datasets/upload`, {
    method: 'POST',
    body: formData,
  });
  return parseJsonResponse<DatasetPreviewResponse>(response);
}

export async function configureProject(payload: {
  dataset_id: string;
  columns: ColumnSelection[];
  network: NetworkConfig;
}): Promise<ProjectSummary> {
  const response = await fetch(`${apiBaseUrl}/api/projects/configure`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse<ProjectSummary>(response);
}

export async function resetWeights(): Promise<ProjectSummary> {
  const response = await fetch(`${apiBaseUrl}/api/projects/reset-weights`, { method: 'POST' });
  return parseJsonResponse<ProjectSummary>(response);
}

export async function startTraining(projectId: string, training: TrainingFormState): Promise<{ session_id: string; snapshot: TrainingSnapshot }> {
  const response = await fetch(`${apiBaseUrl}/api/training/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      project_id: projectId,
      ...training,
    }),
  });
  return parseJsonResponse<{ session_id: string; snapshot: TrainingSnapshot }>(response);
}

export async function controlTraining(sessionId: string, action: 'pause' | 'resume' | 'stop'): Promise<TrainingSnapshot> {
  const response = await fetch(`${apiBaseUrl}/api/training/control/${sessionId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action }),
  });
  return parseJsonResponse<TrainingSnapshot>(response);
}

export async function getTrainingStatus(sessionId: string): Promise<TrainingSnapshot> {
  const response = await fetch(`${apiBaseUrl}/api/training/status/${sessionId}`);
  return parseJsonResponse<TrainingSnapshot>(response);
}

export async function exportModel(): Promise<Blob> {
  const response = await fetch(`${apiBaseUrl}/api/model/export`, { method: 'POST' });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail ?? 'Falha ao exportar o modelo.');
  }
  return response.blob();
}

export async function importModel(file: File): Promise<ProjectSummary> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`${apiBaseUrl}/api/model/import`, {
    method: 'POST',
    body: formData,
  });
  const payload = await parseJsonResponse<{ project: ProjectSummary }>(response);
  return payload.project;
}

export async function runInference(payload: {
  project_id: string;
  rows: Record<string, unknown>[];
  expected_columns: string[];
}): Promise<InferenceResponse> {
  const response = await fetch(`${apiBaseUrl}/api/inference/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse<InferenceResponse>(response);
}

export function getTrainingWebSocketUrl(sessionId: string): string {
  const configuredBase = import.meta.env.VITE_WS_BASE_URL;
  if (configuredBase) {
    return `${configuredBase}/api/training/ws/${sessionId}`;
  }

  const backendBase = new URL(apiBaseUrl);
  const protocol = backendBase.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${backendBase.host}/api/training/ws/${sessionId}`;
}
