import { NeuralNetworkDiagram } from './NeuralNetworkDiagram';
import type { ActivationName, ColumnSelection, NetworkConfig, ProjectSummary } from '../types';

interface ArchitectureTabProps {
  project: ProjectSummary | null;
  network: NetworkConfig;
  selections: ColumnSelection[];
  inputCount: number;
  busy: boolean;
  onNetworkChange: (network: NetworkConfig) => void;
  onConfigureProject: () => Promise<void>;
}

const activationOptions: ActivationName[] = ['relu', 'tanh', 'sigmoid', 'linear'];

export function ArchitectureTab(props: ArchitectureTabProps) {
  const { project, network, selections, inputCount, busy, onNetworkChange, onConfigureProject } = props;

  function updateLayer(index: number, patch: Partial<{ units: number; activation: ActivationName }>) {
    const hidden_layers = network.hidden_layers.map((layer, layerIndex) =>
      layerIndex === index ? { ...layer, ...patch } : layer,
    );
    onNetworkChange({ hidden_layers });
  }

  function addLayer() {
    onNetworkChange({
      hidden_layers: [...network.hidden_layers, { units: 8, activation: 'relu' }],
    });
  }

  function removeLayer(index: number) {
    onNetworkChange({
      hidden_layers: network.hidden_layers.filter((_, layerIndex) => layerIndex !== index),
    });
  }

  return (
    <section className="tab-grid">
      <div className="panel">
        <div className="section-title">
          <h3>Topologia</h3>
        </div>
        <div className="layer-list">
          {network.hidden_layers.length === 0 ? (
            <div className="inline-card">
              <strong>Sem camadas ocultas</strong>
            </div>
          ) : null}
          {network.hidden_layers.map((layer, index) => (
            <div className="layer-card" key={`layer-${index}`}>
              <strong>Camada {index + 1}</strong>
              <label>
                Neurônios
                <input
                  type="number"
                  min={1}
                  max={256}
                  value={layer.units}
                  onChange={(event) => updateLayer(index, { units: Number(event.target.value) || 1 })}
                />
              </label>
              <label>
                Ativação
                <select
                  value={layer.activation}
                  onChange={(event) => updateLayer(index, { activation: event.target.value as ActivationName })}
                >
                  {activationOptions.map((activation) => (
                    <option key={activation} value={activation}>
                      {activation}
                    </option>
                  ))}
                </select>
              </label>
              <button className="button button-ghost" type="button" onClick={() => removeLayer(index)}>
                Remover
              </button>
            </div>
          ))}
        </div>
        <div className="hero-actions">
          <button className="button button-secondary" type="button" onClick={addLayer}>
            Adicionar camada
          </button>
          <button className="button button-primary" type="button" onClick={() => void onConfigureProject()} disabled={busy}>
            Salvar projeto
          </button>
        </div>
      </div>

      <div className="panel diagram-panel">
        <div className="section-title">
          <h3>Arquitetura</h3>
        </div>
        <div className="diagram-frame">
          <NeuralNetworkDiagram
            inputCount={inputCount}
            network={network}
            selections={selections}
            project={project}
          />
        </div>
      </div>
    </section>
  );
}
