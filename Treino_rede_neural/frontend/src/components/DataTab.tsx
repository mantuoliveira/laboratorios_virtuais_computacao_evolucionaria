import { useState, type ChangeEvent } from 'react';
import * as XLSX from 'xlsx';

import type {
  ColumnSelection,
  DatasetPreviewResponse,
  DemoDatasetInfo,
  LocalFileInfo,
} from '../types';

interface DataTabProps {
  demos: DemoDatasetInfo[];
  datasetPreview: DatasetPreviewResponse | null;
  selections: ColumnSelection[];
  fileInfo: LocalFileInfo | null;
  busy: boolean;
  trainRatio: number;
  onFileInfo: (info: LocalFileInfo | null) => void;
  onUpload: (file: File) => Promise<void>;
  onLoadDemo: (demoId: string) => Promise<void>;
  onSelectionChange: (selection: ColumnSelection) => void;
  onTrainRatioChange: (ratio: number) => void;
}

// ── Split control sub-component ───────────────────────────────────────────────
interface SplitControlProps {
  totalRows: number;
  trainRatio: number;
  onTrainRatioChange: (ratio: number) => void;
}

function SplitControl({ totalRows, trainRatio, onTrainRatioChange }: SplitControlProps) {
  const trainPct = Math.round(trainRatio * 100);
  const valPct = 100 - trainPct;
  const trainRows = Math.max(1, Math.floor(totalRows * trainRatio));
  const valRows = totalRows - trainRows;

  return (
    <div className="split-control">
      <div className="split-bar-wrap">
        <div
          className="split-bar-train"
          style={{ width: `${trainPct}%` }}
          title={`Treino: ${trainPct}%`}
        >
          {trainPct >= 20 ? `Treino ${trainPct}%` : ''}
        </div>
        <div
          className="split-bar-val"
          style={{ width: `${valPct}%` }}
          title={`Validação: ${valPct}%`}
        >
          {valPct >= 10 ? `Val. ${valPct}%` : ''}
        </div>
      </div>
      <input
        className="split-slider"
        type="range"
        min={10}
        max={99}
        step={1}
        value={trainPct}
        onChange={(e) => onTrainRatioChange(Number(e.target.value) / 100)}
      />
      <div className="split-counts">
        <span className="split-count-train">
          <strong>{trainRows}</strong> amostras de treino
        </span>
        <span className="split-count-val">
          <strong>{valRows}</strong> amostras de validação
        </span>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────

async function inspectLocalFile(file: File): Promise<LocalFileInfo | null> {
  try {
    const buffer = await file.arrayBuffer();
    const workbook = XLSX.read(buffer, { type: 'array' });
    const sheetName = workbook.SheetNames[0];
    const sheet = workbook.Sheets[sheetName];
    const rows = XLSX.utils.sheet_to_json(sheet, { header: 1 }) as unknown[][];
    return {
      fileName: file.name,
      sheetName,
      estimatedRows: Math.max(rows.length - 1, 0),
    };
  } catch {
    return null;
  }
}

export function DataTab(props: DataTabProps) {
  const { demos, datasetPreview, selections, fileInfo, busy, trainRatio, onFileInfo, onUpload, onLoadDemo, onSelectionChange, onTrainRatioChange } = props;
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Derivado do datasetPreview para sobreviver à troca de abas
  const activeDemoId =
    datasetPreview?.source === 'demo'
      ? (demos.find((d) => d.filename === datasetPreview.filename)?.demo_id ?? null)
      : null;

  const selectionMap = new Map(selections.map((selection) => [selection.name, selection]));

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    if (file.name.toLowerCase().endsWith('.numbers')) {
      setUploadError('Arquivos Numbers ainda não são suportados. Use CSV ou XLSX.');
      return;
    }

    setUploadError(null);
    onFileInfo(await inspectLocalFile(file));
    await onUpload(file);
    event.target.value = '';
  }

  async function handleLoadDemo(demoId: string) {
    onFileInfo(null);
    await onLoadDemo(demoId);
  }

  return (
    <section className="tab-grid">
      <div className="panel hero-panel">
        <h2>Dados</h2>
        <div className="hero-actions">
          <label className="button button-primary">
            Importar CSV/XLSX
            <input hidden type="file" accept=".csv,.xlsx,.xls,.numbers" onChange={handleFileChange} />
          </label>
        </div>
        {uploadError ? <p className="error-text">{uploadError}</p> : null}
        {fileInfo ? (
          <div className="inline-card">
            <strong>{fileInfo.fileName}</strong>
            <span>{fileInfo.sheetName} · ~{fileInfo.estimatedRows} linhas</span>
          </div>
        ) : null}
      </div>

      <div className="panel">
        <div className="section-title">
          <h3>Datasets de demonstração</h3>
        </div>
        <div className="demo-grid">
          {demos.map((demo) => (
            <button
              key={demo.demo_id}
              className={demo.demo_id === activeDemoId ? 'demo-card demo-card--active' : 'demo-card'}
              type="button"
              onClick={() => void handleLoadDemo(demo.demo_id)}
              disabled={busy}
            >
              <strong>{demo.name}</strong>
              <span>{demo.description}</span>
              <small>{demo.tasks.join(' · ')}</small>
            </button>
          ))}
        </div>
      </div>

      {datasetPreview ? (
        <>
          <div className="panel">
            <div className="section-title">
              <h3>Divisão treino / validação</h3>
            </div>
            <SplitControl
              totalRows={datasetPreview.row_count}
              trainRatio={trainRatio}
              onTrainRatioChange={onTrainRatioChange}
            />
          </div>

          <div className="panel">
            <div className="section-title">
              <h3>Resumo do dataset</h3>
              <span>{datasetPreview.filename} · {datasetPreview.row_count} linhas</span>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    {datasetPreview.columns.map((column) => (
                      <th key={column.name}>{column.name}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {datasetPreview.rows.slice(0, 10).map((row, index) => (
                    <tr key={index}>
                      {datasetPreview.columns.map((column) => (
                        <td key={`${index}-${column.name}`}>{String(row[column.name] ?? '')}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="panel">
            <div className="section-title">
              <h3>Colunas</h3>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Coluna</th>
                    <th>Tipo inferido</th>
                    <th>Papel</th>
                    <th>Tarefa</th>
                    <th>Amostras</th>
                  </tr>
                </thead>
                <tbody>
                  {datasetPreview.columns.map((column) => {
                    const current = selectionMap.get(column.name);
                    return (
                      <tr key={column.name}>
                        <td>{column.name}</td>
                        <td>{column.inferred_type}</td>
                        <td>
                          <select
                            value={current?.role ?? 'ignore'}
                            onChange={(event) =>
                              onSelectionChange({
                                name: column.name,
                                role: event.target.value as ColumnSelection['role'],
                                task:
                                  event.target.value === 'output'
                                    ? current?.task ?? 'regression'
                                    : null,
                              })
                            }
                          >
                            <option value="ignore">Ignorar</option>
                            <option value="input">Entrada</option>
                            <option value="output">Saída</option>
                          </select>
                        </td>
                        <td>
                          <select
                            value={current?.task ?? 'regression'}
                            disabled={current?.role !== 'output'}
                            onChange={(event) =>
                              onSelectionChange({
                                name: column.name,
                                role: current?.role ?? 'output',
                                task: event.target.value as NonNullable<ColumnSelection['task']>,
                              })
                            }
                          >
                            <option value="regression">Regressão</option>
                            <option value="classification">Classificação</option>
                          </select>
                        </td>
                        <td>{column.sample_values.map((value) => String(value ?? '∅')).join(', ')}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : null}
    </section>
  );
}
