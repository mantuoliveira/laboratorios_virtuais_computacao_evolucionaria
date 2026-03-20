import type { ComponentType } from 'react';
import PlotModule from 'react-plotly.js';

import type { ProjectSummary, TrainingFormState, TrainingSnapshot } from '../types';

interface TrainingTabProps {
  project: ProjectSummary | null;
  training: TrainingFormState;
  snapshot: TrainingSnapshot | null;
  busy: boolean;
  onTrainingChange: (next: TrainingFormState) => void;
  onStart: () => Promise<void>;
  onControl: (action: 'pause' | 'resume' | 'stop') => Promise<void>;
  onReset: () => Promise<void>;
}

const Plot = ((PlotModule as { default?: unknown }).default ?? PlotModule) as ComponentType<{
  data: unknown[];
  layout: Record<string, unknown>;
  config: Record<string, unknown>;
  style: Record<string, string>;
}>;

function updateTrainingValue(
  training: TrainingFormState,
  key: keyof Omit<TrainingFormState, 'losses' | 'optimizer'>,
  value: number,
) {
  return { ...training, [key]: value };
}

export function TrainingTab(props: TrainingTabProps) {
  const { project, training, snapshot, busy, onTrainingChange, onStart, onControl, onReset } = props;

  return (
    <section className="tab-grid">
      <div className="panel">
        <div className="section-title">
          <h3>Treinamento</h3>
        </div>

        {!project?.ready_for_training ? (
          <p className="empty-state">Configure o projeto para liberar o treino.</p>
        ) : (
          <>
            <div className="form-grid">
              <label>
                Algoritmo
                <select
                  value={training.optimizer}
                  onChange={(event) =>
                    onTrainingChange({ ...training, optimizer: event.target.value as TrainingFormState['optimizer'] })
                  }
                >
                  <option value="gd">Gradiente Descendente</option>
                  <option value="momentum">Gradiente Descendente com Momentum</option>
                  <option value="adam">Adam</option>
                </select>
              </label>

              <label>
                Iterações
                <input
                  type="number"
                  min={1}
                  max={20000}
                  value={training.iterations}
                  onChange={(event) => onTrainingChange(updateTrainingValue(training, 'iterations', Number(event.target.value) || 1))}
                />
              </label>

              <label>
                Taxa de aprendizado
                <input
                  type="number"
                  step="0.0001"
                  min={0.0001}
                  value={training.learning_rate}
                  onChange={(event) =>
                    onTrainingChange(updateTrainingValue(training, 'learning_rate', Number(event.target.value) || 0.001))
                  }
                />
              </label>

              {training.optimizer === 'momentum' ? (
                <label>
                  Beta
                  <input
                    type="number"
                    step="0.01"
                    min={0.01}
                    max={0.999}
                    value={training.beta}
                    onChange={(event) => onTrainingChange(updateTrainingValue(training, 'beta', Number(event.target.value) || 0.9))}
                  />
                </label>
              ) : null}

              {training.optimizer === 'adam' ? (
                <>
                  <label>
                    Beta 1
                    <input
                      type="number"
                      step="0.001"
                      min={0.01}
                      max={0.999}
                      value={training.beta1}
                      onChange={(event) => onTrainingChange(updateTrainingValue(training, 'beta1', Number(event.target.value) || 0.9))}
                    />
                  </label>
                  <label>
                    Beta 2
                    <input
                      type="number"
                      step="0.001"
                      min={0.01}
                      max={0.9999}
                      value={training.beta2}
                      onChange={(event) => onTrainingChange(updateTrainingValue(training, 'beta2', Number(event.target.value) || 0.999))}
                    />
                  </label>
                  <label>
                    Epsilon
                    <input
                      type="number"
                      step="0.00000001"
                      min={0.00000001}
                      value={training.epsilon}
                      onChange={(event) =>
                        onTrainingChange(updateTrainingValue(training, 'epsilon', Number(event.target.value) || 0.00000001))
                      }
                    />
                  </label>
                </>
              ) : null}
            </div>

            <div className="loss-grid">
              {project.outputs.map((output) => (
                <label key={output.name}>
                  Perda de {output.name}
                  <select
                    value={training.losses[output.name] ?? output.default_loss}
                    onChange={(event) =>
                      onTrainingChange({
                        ...training,
                        losses: {
                          ...training.losses,
                          [output.name]: event.target.value,
                        },
                      })
                    }
                  >
                    {output.task === 'regression' ? (
                      <>
                        <option value="mse">MSE</option>
                        <option value="mae">MAE</option>
                      </>
                    ) : output.output_dim === 1 ? (
                      <option value="binary_cross_entropy">Binary Cross-Entropy</option>
                    ) : (
                      <option value="cross_entropy">Cross-Entropy</option>
                    )}
                  </select>
                </label>
              ))}
            </div>

            <div className="hero-actions">
              <button className="button button-primary" type="button" onClick={() => void onStart()} disabled={busy}>
                Iniciar
              </button>
              <button
                className="button button-secondary"
                type="button"
                onClick={() => void onControl('pause')}
                disabled={snapshot?.status !== 'running'}
              >
                Pausar
              </button>
              <button
                className="button button-secondary"
                type="button"
                onClick={() => void onControl('resume')}
                disabled={snapshot?.status !== 'paused'}
              >
                Retomar
              </button>
              <button
                className="button button-ghost"
                type="button"
                onClick={() => void onControl('stop')}
                disabled={!snapshot || !['running', 'paused'].includes(snapshot.status)}
              >
                Parar
              </button>
              <button
                className="button button-danger"
                type="button"
                onClick={() => void onReset()}
                disabled={busy || snapshot?.status === 'running' || snapshot?.status === 'paused'}
                title="Reinicializa todos os pesos aleatoriamente e limpa o histórico"
              >
                Resetar pesos
              </button>
            </div>
          </>
        )}
      </div>

      <div className="panel">
        <div className="section-title">
          <h3>Perda</h3>
        </div>
        {snapshot ? (
          <Plot
            data={[
              // ── Total train loss ──────────────────────────────────────────
              {
                x: snapshot.total_loss_history.map((_, i) => i + 1),
                y: snapshot.total_loss_history,
                type: 'scatter',
                mode: 'lines',
                name: 'Treino (total)',
                line: { color: '#f97316', width: 2.5 },
              },
              // ── Total validation loss ─────────────────────────────────────
              ...((snapshot.val_total_loss_history ?? []).length > 0
                ? [
                    {
                      x: (snapshot.val_total_loss_history ?? []).map((_, i) => i + 1),
                      y: snapshot.val_total_loss_history ?? [],
                      type: 'scatter' as const,
                      mode: 'lines' as const,
                      name: 'Validação (total)',
                      line: { color: '#7c3aed', width: 2.5, dash: 'dash' as const },
                    },
                  ]
                : []),
              // ── Per-output train loss ─────────────────────────────────────
              ...Object.entries(snapshot.loss_history_by_output).map(([name, values], i) => ({
                x: values.map((_, vi) => vi + 1),
                y: values,
                type: 'scatter' as const,
                mode: 'lines' as const,
                name: `${name} (treino)`,
                visible: 'legendonly' as const,
                line: { width: 1.5, color: ['#0ea5e9', '#14b8a6', '#ef4444', '#f59e0b'][i % 4] },
              })),
              // ── Per-output validation loss ────────────────────────────────
              ...Object.entries(snapshot.val_loss_history_by_output ?? {}).map(([name, values], i) => ({
                x: values.map((_, vi) => vi + 1),
                y: values,
                type: 'scatter' as const,
                mode: 'lines' as const,
                name: `${name} (val.)`,
                visible: 'legendonly' as const,
                line: { width: 1.5, dash: 'dot' as const, color: ['#0ea5e9', '#14b8a6', '#ef4444', '#f59e0b'][i % 4] },
              })),
            ]}
            layout={{
              paper_bgcolor: 'rgba(0,0,0,0)',
              plot_bgcolor: 'rgba(255,255,255,0.75)',
              margin: { l: 50, r: 20, b: 45, t: 10 },
              xaxis: { title: 'Iteração' },
              yaxis: { title: 'Perda' },
              legend: { orientation: 'h', y: -0.25 },
              shapes: snapshot.best_iteration != null ? [
                {
                  type: 'line',
                  x0: snapshot.best_iteration,
                  x1: snapshot.best_iteration,
                  y0: 0, y1: 1, yref: 'paper',
                  line: { color: '#7c3aed', width: 2, dash: 'dot' },
                },
              ] : [],
              annotations: snapshot.best_iteration != null ? [
                {
                  x: snapshot.best_iteration,
                  y: 1, yref: 'paper',
                  text: `melhor val. (it. ${snapshot.best_iteration})`,
                  showarrow: false,
                  xanchor: 'left',
                  font: { color: '#7c3aed', size: 11 },
                  bgcolor: 'rgba(245,243,255,0.85)',
                  bordercolor: '#7c3aed',
                  borderwidth: 1,
                  borderpad: 3,
                },
              ] : [],
            }}
            config={{ responsive: true, displaylogo: false }}
            style={{ width: '100%', height: '380px' }}
          />
        ) : (
          <p className="empty-state">Inicie o treino para ver o gráfico.</p>
        )}
      </div>

      <div className="panel">
        <div className="section-title">
          <h3>Métricas</h3>
        </div>
        {snapshot ? (
          <>
            <div className="status-strip">
              <span className={`pill pill-${snapshot.status}`}>{snapshot.status}</span>
              <span>
                Iteração {snapshot.current_iteration} / {snapshot.total_iterations}
              </span>
              <span>Otimizador: {snapshot.optimizer}</span>
            </div>
            {snapshot.best_iteration != null && (
              <div className="metric-card metric-card--best">
                <strong>🏆 Melhor pesos salvos</strong>
                <span>iteração {snapshot.best_iteration} · perda val. {snapshot.best_val_metric?.toFixed(4)}</span>
              </div>
            )}
            <div className="metric-grid">
              {Object.entries(snapshot.metrics).map(([key, metric]) => (
                <div className="metric-card" key={key}>
                  <strong>{metric.label}</strong>
                  <span>{metric.value.toFixed(4)}</span>
                </div>
              ))}
            </div>
            {snapshot.error_message ? <p className="error-text">{snapshot.error_message}</p> : null}
          </>
        ) : (
          <p className="empty-state">Nenhuma sessão de treinamento foi iniciada ainda.</p>
        )}
      </div>
    </section>
  );
}
