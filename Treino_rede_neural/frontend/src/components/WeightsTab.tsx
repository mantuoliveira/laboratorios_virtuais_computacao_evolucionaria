import type { ChangeEvent } from 'react';

import type { InferenceResponse, ProjectSummary } from '../types';

interface WeightsTabProps {
  project: ProjectSummary | null;
  inferenceRows: Record<string, unknown>[];
  inferenceResponse: InferenceResponse | null;
  expectedColumns: string[];
  busy: boolean;
  onImport: (file: File) => Promise<void>;
  onExport: () => Promise<void>;
  onInferenceRowChange: (rowIndex: number, field: string, value: string) => void;
  onAddRow: () => void;
  onRemoveRow: (rowIndex: number) => void;
  onToggleExpected: (outputName: string) => void;
  onRunInference: () => Promise<void>;
}

export function WeightsTab(props: WeightsTabProps) {
  const {
    project,
    inferenceRows,
    inferenceResponse,
    expectedColumns,
    busy,
    onImport,
    onExport,
    onInferenceRowChange,
    onAddRow,
    onRemoveRow,
    onToggleExpected,
    onRunInference,
  } = props;

  async function handleImport(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    await onImport(file);
    event.target.value = '';
  }

  return (
    <section className="tab-grid">
      <div className="panel">
        <div className="section-title">
          <h3>Modelo ativo</h3>
        </div>
        {project ? (
          <div className="project-card">
            <div className="project-card-header">
              <span className="project-card-source">
                {project.source_filename ?? 'modelo importado'}
              </span>
              <span className={`pill ${project.trained ? 'pill-completed' : 'pill-idle'}`}>
                {project.trained ? 'Treinado' : 'Não treinado'}
              </span>
            </div>
            <div className="project-card-stats">
              <span>{project.input_columns.length} entrada{project.input_columns.length !== 1 ? 's' : ''}</span>
              <span className="project-card-sep">·</span>
              <span>
                {project.network.hidden_layers.length === 0
                  ? 'sem camadas ocultas'
                  : `${project.network.hidden_layers.length} camada${project.network.hidden_layers.length !== 1 ? 's' : ''} oculta${project.network.hidden_layers.length !== 1 ? 's' : ''}`}
              </span>
              <span className="project-card-sep">·</span>
              <span>
                {project.outputs.map((o) => `${o.name} (${o.task === 'regression' ? 'regressão' : 'classificação'})`).join(', ')}
              </span>
            </div>
          </div>
        ) : (
          <p className="empty-state">Nenhum modelo carregado. Configure e treine uma rede ou importe um pacote.</p>
        )}
        <div className="hero-actions">
          <button className="button button-primary" type="button" onClick={() => void onExport()} disabled={!project?.trained || busy}>
            Exportar pesos
          </button>
          <label className="button button-secondary">
            Importar pacote
            <input hidden type="file" accept=".zip" onChange={handleImport} />
          </label>
        </div>
      </div>

      {project ? (
        <>
          <div className="panel">
            <div className="section-title">
              <h3>Tabela de teste</h3>
            </div>

            <div className="expected-toggle-row">
              {project.outputs.map((output) => (
                <label className="checkbox-line" key={output.name}>
                  <input
                    type="checkbox"
                    checked={expectedColumns.includes(output.name)}
                    onChange={() => onToggleExpected(output.name)}
                  />
                  Esperado em {output.name}
                </label>
              ))}
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    {project.input_columns.map((column) => (
                      <th key={column}>{column}</th>
                    ))}
                    {expectedColumns.map((column) => (
                      <th key={`expected-${column}`}>{column} esperado</th>
                    ))}
                    {project.outputs.map((output) => (
                      <th key={`pred-${output.name}`}>{output.name} previsto</th>
                    ))}
                    <th>Ações</th>
                  </tr>
                </thead>
                <tbody>
                  {inferenceRows.map((row, rowIndex) => (
                    <tr key={`row-${rowIndex}`}>
                      {project.input_columns.map((column) => (
                        <td key={`${rowIndex}-${column}`}>
                          <input
                            value={String(row[column] ?? '')}
                            onChange={(event) => onInferenceRowChange(rowIndex, column, event.target.value)}
                          />
                        </td>
                      ))}
                      {expectedColumns.map((column) => (
                        <td key={`${rowIndex}-expected-${column}`}>
                          <input
                            value={String(row[column] ?? '')}
                            onChange={(event) => onInferenceRowChange(rowIndex, column, event.target.value)}
                          />
                        </td>
                      ))}
                      {project.outputs.map((output) => (
                        <td key={`${rowIndex}-prediction-${output.name}`}>
                          {inferenceResponse?.rows[rowIndex]?.predictions[output.name]?.display_value ?? '—'}
                        </td>
                      ))}
                      <td>
                        <button className="button button-ghost" type="button" onClick={() => onRemoveRow(rowIndex)}>
                          Remover
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="hero-actions">
              <button className="button button-secondary" type="button" onClick={onAddRow}>
                Adicionar linha
              </button>
              <button className="button button-primary" type="button" onClick={() => void onRunInference()} disabled={busy}>
                Executar
              </button>
            </div>
          </div>

          <div className="panel">
            <div className="section-title">
              <h3>Métricas</h3>
            </div>
            {inferenceResponse?.metrics ? (
              <div className="metric-grid">
                {Object.entries(inferenceResponse.metrics.summary).map(([key, value]) => (
                  <div className="metric-card" key={key}>
                    <strong>{key}</strong>
                    <span>{value.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="empty-state">Marque uma saída esperada para comparar.</p>
            )}
          </div>
        </>
      ) : null}
    </section>
  );
}
