import type { Edge, Node } from 'reactflow';
import { MarkerType } from 'reactflow';

import type { ColumnSelection, OutputSpec, ProjectSummary, NetworkConfig } from '../types';

interface GraphPayload {
  nodes: Node[];
  edges: Edge[];
}

function outputLabelsFromSelections(selections: ColumnSelection[]): { name: string; detail: string }[] {
  return selections
    .filter((selection) => selection.role === 'output')
    .map((selection) => ({
      name: selection.name,
      detail: selection.task === 'regression' ? 'regressão' : 'classificação',
    }));
}

export function buildNetworkGraph(params: {
  inputCount: number;
  network: NetworkConfig;
  selections: ColumnSelection[];
  project: ProjectSummary | null;
}): GraphPayload {
  const { inputCount, network, selections, project } = params;
  const outputs: { name: string; detail: string }[] = project
    ? project.outputs.map((output: OutputSpec) => ({
        name: output.name,
        detail:
          output.task === 'regression'
            ? '1 neurônio linear'
            : output.output_dim === 1
              ? '1 logit binário'
              : `${output.output_dim} logits`,
      }))
    : outputLabelsFromSelections(selections);

  const nodes: Node[] = [];
  const edges: Edge[] = [];
  const hidden = network.hidden_layers;
  const laneHeight = 160;

  nodes.push({
    id: 'input',
    position: { x: 40, y: 120 },
    data: { label: `Entradas\n${Math.max(inputCount, 1)} colunas` },
    type: 'input',
    style: {
      width: 180,
      padding: 18,
      borderRadius: 20,
      background: '#0f172a',
      color: '#f8fafc',
      border: '2px solid #38bdf8',
      whiteSpace: 'pre-line',
      fontWeight: 700,
    },
  });

  hidden.forEach((layer, index) => {
    nodes.push({
      id: `hidden-${index}`,
      position: { x: 320 + index * 240, y: 120 },
      data: { label: `Camada ${index + 1}\n${layer.units} neurônios\n${layer.activation}` },
      style: {
        width: 180,
        padding: 18,
        borderRadius: 20,
        background: '#fff7ed',
        color: '#7c2d12',
        border: '2px solid #fb923c',
        whiteSpace: 'pre-line',
        fontWeight: 700,
      },
    });
  });

  const lastNodeId = hidden.length > 0 ? `hidden-${hidden.length - 1}` : 'input';
  const lastNodeX = hidden.length > 0 ? 320 + (hidden.length - 1) * 240 : 40;

  outputs.forEach((output, index) => {
    const y = 40 + index * laneHeight;
    const outputId = `output-${output.name}`;
    nodes.push({
      id: outputId,
      position: { x: lastNodeX + 280, y },
      data: { label: `${output.name}\n${output.detail}` },
      type: 'output',
      style: {
        width: 220,
        padding: 18,
        borderRadius: 20,
        background: '#ecfeff',
        color: '#155e75',
        border: '2px solid #06b6d4',
        whiteSpace: 'pre-line',
        fontWeight: 700,
      },
    });
    edges.push({
      id: `edge-${lastNodeId}-${outputId}`,
      source: lastNodeId,
      target: outputId,
      markerEnd: { type: MarkerType.ArrowClosed, color: '#0f172a' },
      style: { stroke: '#0f172a', strokeWidth: 2 },
    });
  });

  if (hidden.length > 0) {
    edges.push({
      id: 'edge-input-hidden-0',
      source: 'input',
      target: 'hidden-0',
      markerEnd: { type: MarkerType.ArrowClosed, color: '#0f172a' },
      style: { stroke: '#0f172a', strokeWidth: 2 },
    });
    hidden.forEach((_, index) => {
      if (index === 0) {
        return;
      }
      edges.push({
        id: `edge-hidden-${index - 1}-${index}`,
        source: `hidden-${index - 1}`,
        target: `hidden-${index}`,
        markerEnd: { type: MarkerType.ArrowClosed, color: '#0f172a' },
        style: { stroke: '#0f172a', strokeWidth: 2 },
      });
    });
  }

  return { nodes, edges };
}
