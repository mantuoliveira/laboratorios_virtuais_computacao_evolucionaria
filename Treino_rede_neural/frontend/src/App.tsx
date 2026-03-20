import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import 'reactflow/dist/style.css';

import './App.css';

import {
  configureProject,
  controlTraining,
  exportModel,
  getActiveProject,
  getTrainingStatus,
  getTrainingWebSocketUrl,
  importModel,
  listDemoDatasets,
  loadDemoDataset,
  resetWeights,
  runInference,
  startTraining,
  uploadDataset,
} from './api';
import { ArchitectureTab } from './components/ArchitectureTab';
import { DataTab } from './components/DataTab';
import { TrainingTab } from './components/TrainingTab';
import { WeightsTab } from './components/WeightsTab';
import type {
  ColumnInfo,
  ColumnSelection,
  DatasetPreviewResponse,
  DemoDatasetInfo,
  LocalFileInfo,
  NetworkConfig,
  ProjectSummary,
  TrainingEvent,
  TrainingFormState,
  TrainingSnapshot,
  InferenceResponse,
} from './types';

type TabId = 'dados' | 'arquitetura' | 'treinamento' | 'pesos';

const tabItems: { id: TabId; label: string }[] = [
  { id: 'dados', label: 'Dados' },
  { id: 'arquitetura', label: 'Arquitetura' },
  { id: 'treinamento', label: 'Treinamento' },
  { id: 'pesos', label: 'Pesos e teste' },
];

const defaultNetwork: NetworkConfig = {
  hidden_layers: [{ units: 8, activation: 'relu' }],
};

const defaultTraining: TrainingFormState = {
  optimizer: 'adam',
  iterations: 200,
  learning_rate: 0.01,
  beta: 0.9,
  beta1: 0.9,
  beta2: 0.999,
  epsilon: 0.00000001,
  losses: {},
  train_ratio: 0.8,
};

function isLikelyRegression(column: ColumnInfo): boolean {
  const numericType = /(int|float|double)/i.test(column.inferred_type);
  const uniqueCount = new Set(column.sample_values.map((value) => String(value))).size;
  return numericType && uniqueCount >= 4;
}

function deriveDefaultSelections(columns: ColumnInfo[]): ColumnSelection[] {
  return columns.map((column, index) => ({
    name: column.name,
    role: index === columns.length - 1 ? 'output' : 'input',
    task: index === columns.length - 1 ? (isLikelyRegression(column) ? 'regression' : 'classification') : null,
  }));
}

function createRows(project: ProjectSummary | null, count = 3): Record<string, unknown>[] {
  if (!project) {
    return [];
  }
  return Array.from({ length: count }, () =>
    project.input_columns.reduce<Record<string, unknown>>((row, column) => {
      row[column] = '';
      return row;
    }, {}),
  );
}

function synchronizeTrainingLosses(project: ProjectSummary | null, current: TrainingFormState): TrainingFormState {
  if (!project) {
    return current;
  }
  const losses = project.outputs.reduce<Record<string, string>>((accumulator, output) => {
    accumulator[output.name] = current.losses[output.name] ?? output.default_loss;
    return accumulator;
  }, {});
  return { ...current, losses };
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dados');
  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [demos, setDemos] = useState<DemoDatasetInfo[]>([]);
  const [datasetPreview, setDatasetPreview] = useState<DatasetPreviewResponse | null>(null);
  const [columnSelections, setColumnSelections] = useState<ColumnSelection[]>([]);
  const [network, setNetwork] = useState<NetworkConfig>(defaultNetwork);
  const [activeProject, setActiveProject] = useState<ProjectSummary | null>(null);
  const [training, setTraining] = useState<TrainingFormState>(defaultTraining);
  const [trainingSnapshot, setTrainingSnapshot] = useState<TrainingSnapshot | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [fileInfo, setFileInfo] = useState<LocalFileInfo | null>(null);
  const [inferenceRows, setInferenceRows] = useState<Record<string, unknown>[]>([]);
  const [expectedColumns, setExpectedColumns] = useState<string[]>([]);
  const [inferenceResponse, setInferenceResponse] = useState<InferenceResponse | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pollingRef = useRef<number | null>(null);

  useEffect(() => {
    async function bootstrap() {
      try {
        const [demoItems, currentProject] = await Promise.all([listDemoDatasets(), getActiveProject()]);
        setDemos(demoItems);
        if (currentProject) {
          setActiveProject(currentProject);
          setNetwork(currentProject.network);
          setTraining((current) => synchronizeTrainingLosses(currentProject, current));
          setInferenceRows(createRows(currentProject));
        }
      } catch (error) {
        setErrorMessage(error instanceof Error ? error.message : 'Falha ao carregar o estado inicial.');
      }
    }
    void bootstrap();
    return () => {
      wsRef.current?.close();
      if (pollingRef.current) {
        window.clearInterval(pollingRef.current);
      }
    };
  }, []);

  const stopPolling = useCallback(() => {
    if (pollingRef.current) {
      window.clearInterval(pollingRef.current);
      pollingRef.current = null;
    }
  }, []);

  const startPolling = useCallback((activeSessionId: string) => {
    if (pollingRef.current) {
      return;
    }
    pollingRef.current = window.setInterval(async () => {
      try {
        const snapshot = await getTrainingStatus(activeSessionId);
        setTrainingSnapshot(snapshot);
        if (snapshot.status === 'completed') {
          setActiveProject((current) => (current ? { ...current, trained: true } : current));
          stopPolling();
        }
        if (snapshot.status === 'error' && snapshot.error_message) {
          setErrorMessage(snapshot.error_message);
          stopPolling();
        }
        if (snapshot.status === 'stopped') {
          stopPolling();
        }
      } catch (error) {
        setErrorMessage(error instanceof Error ? error.message : 'Falha ao consultar o treinamento.');
        stopPolling();
      }
    }, 400);
  }, [stopPolling]);

  useEffect(() => {
    if (!sessionId) {
      return;
    }

    stopPolling();
    const socket = new WebSocket(getTrainingWebSocketUrl(sessionId));
    wsRef.current = socket;
    let websocketConnected = false;

    socket.onopen = () => {
      websocketConnected = true;
    };
    socket.onmessage = (event) => {
      const payload = JSON.parse(event.data) as TrainingEvent;
      setTrainingSnapshot(payload.snapshot);
      if (payload.event === 'training_completed') {
        setActiveProject((current) => (current ? { ...current, trained: true } : current));
      }
      if (payload.event === 'training_error' && payload.snapshot.error_message) {
        setErrorMessage(payload.snapshot.error_message);
      }
    };
    socket.onerror = () => {
      startPolling(sessionId);
    };
    socket.onclose = () => {
      if (!websocketConnected) {
        startPolling(sessionId);
      }
    };

    return () => {
      socket.close();
      stopPolling();
    };
  }, [sessionId, startPolling, stopPolling]);

  const selectedInputCount = useMemo(
    () => columnSelections.filter((selection) => selection.role === 'input').length || activeProject?.input_columns.length || 0,
    [columnSelections, activeProject],
  );

  function clearMessages() {
    setErrorMessage(null);
  }

  function handleSelectionChange(nextSelection: ColumnSelection) {
    setColumnSelections((current) =>
      current.map((selection) => (selection.name === nextSelection.name ? nextSelection : selection)),
    );
  }

  async function withFeedback(task: () => Promise<void>) {
    clearMessages();
    setBusy(true);
    try {
      await task();
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Algo deu errado.');
    } finally {
      setBusy(false);
    }
  }

  async function handleDatasetLoaded(preview: DatasetPreviewResponse) {
    wsRef.current?.close();
    stopPolling();
    setSessionId(null);
    setDatasetPreview(preview);
    setColumnSelections(deriveDefaultSelections(preview.columns));
    setActiveProject(null);
    setTrainingSnapshot(null);
    setInferenceResponse(null);
    setExpectedColumns([]);
  }

  async function handleUpload(file: File) {
    await withFeedback(async () => {
      const preview = await uploadDataset(file);
      await handleDatasetLoaded(preview);
    });
  }

  async function handleLoadDemo(demoId: string) {
    await withFeedback(async () => {
      const preview = await loadDemoDataset(demoId);
      await handleDatasetLoaded(preview);
    });
  }

  async function handleConfigureProject() {
    if (!datasetPreview) {
      setErrorMessage('Carregue um dataset antes de salvar a arquitetura.');
      return;
    }

    await withFeedback(async () => {
      const project = await configureProject({
        dataset_id: datasetPreview.dataset_id,
        columns: columnSelections,
        network,
      });
      stopPolling();
      setSessionId(null);
      setActiveProject(project);
      setTraining((current) => synchronizeTrainingLosses(project, current));
      setInferenceRows(createRows(project));
      setExpectedColumns([]);
      setInferenceResponse(null);
      setActiveTab('treinamento');
    });
  }

  async function handleResetWeights() {
    await withFeedback(async () => {
      wsRef.current?.close();
      stopPolling();
      setSessionId(null);
      setTrainingSnapshot(null);
      const project = await resetWeights();
      setActiveProject(project);
    });
  }

  async function handleStartTraining() {
    if (!activeProject) {
      setErrorMessage('Configure um projeto antes de iniciar o treinamento.');
      return;
    }
    await withFeedback(async () => {
      wsRef.current?.close();
      stopPolling();
      const response = await startTraining(activeProject.project_id, training);
      setSessionId(response.session_id);
      setTrainingSnapshot(response.snapshot);
    });
  }

  async function handleTrainingControl(action: 'pause' | 'resume' | 'stop') {
    if (!sessionId) {
      setErrorMessage('Nenhuma sessão de treinamento ativa.');
      return;
    }
    await withFeedback(async () => {
      const snapshot = await controlTraining(sessionId, action);
      setTrainingSnapshot(snapshot);
      if (action === 'stop') {
        stopPolling();
      }
    });
  }

  async function handleExportModel() {
    await withFeedback(async () => {
      const blob = await exportModel();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'modelo_mlp.zip';
      anchor.click();
      URL.revokeObjectURL(url);
    });
  }

  async function handleImportModel(file: File) {
    await withFeedback(async () => {
      const project = await importModel(file);
      wsRef.current?.close();
      stopPolling();
      setSessionId(null);
      setActiveProject(project);
      setNetwork(project.network);
      setTraining((current) => synchronizeTrainingLosses(project, current));
      setInferenceRows(createRows(project));
      setExpectedColumns([]);
      setInferenceResponse(null);
      setDatasetPreview(null);
      setColumnSelections([]);
      setActiveTab('pesos');
    });
  }

  function handleInferenceRowChange(rowIndex: number, field: string, value: string) {
    setInferenceRows((current) =>
      current.map((row, index) => (index === rowIndex ? { ...row, [field]: value } : row)),
    );
  }

  function handleAddInferenceRow() {
    if (!activeProject) {
      return;
    }
    setInferenceRows((current) => [...current, ...createRows(activeProject, 1)]);
  }

  function handleRemoveInferenceRow(rowIndex: number) {
    setInferenceRows((current) => current.filter((_, index) => index !== rowIndex));
  }

  function handleToggleExpected(outputName: string) {
    setExpectedColumns((current) =>
      current.includes(outputName) ? current.filter((name) => name !== outputName) : [...current, outputName],
    );
  }

  async function handleRunInference() {
    if (!activeProject) {
      setErrorMessage('Nenhum projeto ativo para inferência.');
      return;
    }
    await withFeedback(async () => {
      const response = await runInference({
        project_id: activeProject.project_id,
        rows: inferenceRows,
        expected_columns: expectedColumns,
      });
      setInferenceResponse(response);
    });
  }

  return (
    <div className="shell">
      {errorMessage ? <div className="flash flash-error">{errorMessage}</div> : null}

      <nav className="tab-bar">
        {tabItems.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={tab.id === activeTab ? 'tab-button active' : 'tab-button'}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {activeTab === 'dados' ? (
        <DataTab
          demos={demos}
          datasetPreview={datasetPreview}
          selections={columnSelections}
          fileInfo={fileInfo}
          busy={busy}
          trainRatio={training.train_ratio}
          onFileInfo={setFileInfo}
          onUpload={handleUpload}
          onLoadDemo={handleLoadDemo}
          onSelectionChange={handleSelectionChange}
          onTrainRatioChange={(ratio) => setTraining((t) => ({ ...t, train_ratio: ratio }))}
        />
      ) : null}

      {activeTab === 'arquitetura' ? (
        <ArchitectureTab
          project={activeProject}
          network={network}
          selections={columnSelections}
          inputCount={selectedInputCount}
          busy={busy}
          onNetworkChange={setNetwork}
          onConfigureProject={handleConfigureProject}
        />
      ) : null}

      {activeTab === 'treinamento' ? (
        <TrainingTab
          project={activeProject}
          training={training}
          snapshot={trainingSnapshot}
          busy={busy}
          onTrainingChange={setTraining}
          onStart={handleStartTraining}
          onControl={handleTrainingControl}
          onReset={handleResetWeights}
        />
      ) : null}

      {activeTab === 'pesos' ? (
        <WeightsTab
          project={activeProject}
          inferenceRows={inferenceRows}
          inferenceResponse={inferenceResponse}
          expectedColumns={expectedColumns}
          busy={busy}
          onImport={handleImportModel}
          onExport={handleExportModel}
          onInferenceRowChange={handleInferenceRowChange}
          onAddRow={handleAddInferenceRow}
          onRemoveRow={handleRemoveInferenceRow}
          onToggleExpected={handleToggleExpected}
          onRunInference={handleRunInference}
        />
      ) : null}
    </div>
  );
}
