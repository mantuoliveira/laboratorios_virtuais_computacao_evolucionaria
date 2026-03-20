export type ColumnRole = 'ignore' | 'input' | 'output';
export type OutputTask = 'classification' | 'regression';
export type ActivationName = 'relu' | 'tanh' | 'sigmoid' | 'linear';
export type OptimizerName = 'gd' | 'momentum' | 'adam';

export interface DemoDatasetInfo {
  demo_id: string;
  name: string;
  description: string;
  filename: string;
  tasks: string[];
}

export interface ColumnInfo {
  name: string;
  inferred_type: string;
  sample_values: unknown[];
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  filename: string;
  rows: Record<string, unknown>[];
  columns: ColumnInfo[];
  row_count: number;
  source: 'upload' | 'demo';
}

export interface ColumnSelection {
  name: string;
  role: ColumnRole;
  task: OutputTask | null;
}

export interface LayerSpec {
  units: number;
  activation: ActivationName;
}

export interface NetworkConfig {
  hidden_layers: LayerSpec[];
}

export interface OutputSpec {
  name: string;
  task: OutputTask;
  output_dim: number;
  classes?: string[] | null;
  default_loss: string;
}

export interface ProjectSummary {
  project_id: string;
  dataset_id?: string | null;
  name: string;
  ready_for_training: boolean;
  trained: boolean;
  input_columns: string[];
  outputs: OutputSpec[];
  network: NetworkConfig;
  normalizations: Record<string, { mean: number; std: number }>;
  source_filename?: string | null;
}

export interface MetricValue {
  label: string;
  value: number;
}

export interface TrainingSnapshot {
  session_id: string;
  project_id: string;
  status: 'idle' | 'running' | 'paused' | 'stopped' | 'completed' | 'error';
  current_iteration: number;
  total_iterations: number;
  total_loss_history: number[];
  loss_history_by_output: Record<string, number[]>;
  val_total_loss_history: number[];
  val_loss_history_by_output: Record<string, number[]>;
  best_iteration: number | null;
  best_val_metric: number | null;
  metrics: Record<string, MetricValue>;
  optimizer: OptimizerName;
  started_at?: string | null;
  finished_at?: string | null;
  error_message?: string | null;
}

export interface TrainingEvent {
  event: string;
  snapshot: TrainingSnapshot;
}

export interface PredictionCell {
  output_name: string;
  display_value: string;
  raw_value: number | number[];
}

export interface InferenceRowResult {
  input_row: Record<string, unknown>;
  predictions: Record<string, PredictionCell>;
}

export interface InferenceMetrics {
  summary: Record<string, number>;
  by_output: Record<string, Record<string, number>>;
}

export interface InferenceResponse {
  rows: InferenceRowResult[];
  metrics?: InferenceMetrics | null;
}

export interface TrainingFormState {
  optimizer: OptimizerName;
  iterations: number;
  learning_rate: number;
  beta: number;
  beta1: number;
  beta2: number;
  epsilon: number;
  losses: Record<string, string>;
  train_ratio: number;
}

export interface LocalFileInfo {
  fileName: string;
  sheetName: string;
  estimatedRows: number;
}
