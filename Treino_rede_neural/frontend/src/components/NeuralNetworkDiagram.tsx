import type { ColumnSelection, NetworkConfig, ProjectSummary } from '../types';

// ── Layout constants ──────────────────────────────────────────────────────────
const R = 12;          // neuron radius (px)
const V_GAP = 14;      // vertical gap between neuron edges
const SLOT = 2 * R + V_GAP; // height of one neuron slot = 38 px
const H_SPACE = 160;   // horizontal distance between layer x-centres
const PAD_X = 64;      // left / right canvas padding
const PAD_TOP = 12;    // top padding
const LABEL_H = 48;    // reserved space ABOVE the neuron area for layer titles
const SUB_H = 40;      // reserved space BELOW the neuron area for sublabels
const PAD_BOT = 12;    // bottom padding

// Collapse strategy: if a layer has more than MAX_SHOWN neurons, we display
// HALF neurons at the top, a "···" placeholder, then HALF at the bottom.
const MAX_SHOWN = 7;   // show all when units ≤ 7
const HALF = 3;        // neurons on each side when collapsed (3 + ··· + 3 = 7 slots)

// ── Colour palette ────────────────────────────────────────────────────────────
const PALETTE = {
  input: { fill: '#0f172a', stroke: '#38bdf8', text: '#f8fafc', accent: '#38bdf8' },
  hidden: { fill: '#fff7ed', stroke: '#fb923c', text: '#7c2d12', accent: '#fb923c' },
  output: { fill: '#ecfeff', stroke: '#06b6d4', text: '#155e75', accent: '#06b6d4' },
} as const;

// ── Slot helpers ──────────────────────────────────────────────────────────────
type SlotKind = 'neuron' | 'dots';

function getSlots(units: number): SlotKind[] {
  if (units <= MAX_SHOWN) return Array<SlotKind>(units).fill('neuron');
  return [...Array<SlotKind>(HALF).fill('neuron'), 'dots', ...Array<SlotKind>(HALF).fill('neuron')];
}

function neuronAreaHeight(units: number): number {
  return getSlots(units).length * SLOT - V_GAP;
}

// ── Interfaces ────────────────────────────────────────────────────────────────
interface LayerDef {
  units: number;
  kind: 'input' | 'hidden' | 'output';
  title: string;
  sublabels: string[];
}

interface LayerLayout extends LayerDef {
  cx: number; // x-centre of this column
  slots: Array<{ y: number; kind: SlotKind }>;
  neuronYs: number[]; // y positions of REAL neurons (not dots)
  palette: (typeof PALETTE)[keyof typeof PALETTE];
}

// ── Component ─────────────────────────────────────────────────────────────────
interface Props {
  inputCount: number;
  network: NetworkConfig;
  selections: ColumnSelection[];
  project: ProjectSummary | null;
}

export function NeuralNetworkDiagram({ inputCount, network, selections, project }: Props) {
  // ── Build layer definitions ──────────────────────────────────────────────
  const layers: LayerDef[] = [];

  // Input layer
  const nIn = Math.max(inputCount, 1);
  const inputNames = selections.filter((s) => s.role === 'input').map((s) => s.name);
  layers.push({
    units: nIn,
    kind: 'input',
    title: 'Entrada',
    sublabels: nIn <= MAX_SHOWN && inputNames.length > 0 ? inputNames : [`${nIn} atributo${nIn !== 1 ? 's' : ''}`],
  });

  // Hidden layers
  network.hidden_layers.forEach((layer, i) => {
    layers.push({
      units: layer.units,
      kind: 'hidden',
      title: `Camada ${i + 1}`,
      sublabels: [`${layer.units} neurônio${layer.units !== 1 ? 's' : ''}`, layer.activation],
    });
  });

  // Output layer
  let outUnits: number;
  let outSublabels: string[];
  if (project && project.outputs.length > 0) {
    outUnits = project.outputs.reduce((sum, o) => sum + (o.output_dim ?? 1), 0);
    outSublabels =
      project.outputs.length <= 3
        ? project.outputs.map((o) => {
            if (o.task === 'regression') return `${o.name} (linear)`;
            if ((o.output_dim ?? 1) === 1) return `${o.name} (sigmoid)`;
            return `${o.name} (softmax)`;
          })
        : [`${outUnits} neurônio${outUnits !== 1 ? 's' : ''}`];
  } else {
    const outs = selections.filter((s) => s.role === 'output');
    outUnits = Math.max(outs.length, 1);
    outSublabels = outs.length <= 3 && outs.length > 0 ? outs.map((o) => o.name) : [`${outUnits} saída${outUnits !== 1 ? 's' : ''}`];
  }
  layers.push({
    units: outUnits,
    kind: 'output',
    title: 'Saída',
    sublabels: outSublabels,
  });

  // ── Compute SVG dimensions ───────────────────────────────────────────────
  const maxNeuronH = Math.max(...layers.map((l) => neuronAreaHeight(l.units)));
  const svgW = PAD_X * 2 + (layers.length - 1) * H_SPACE;
  const svgH = PAD_TOP + LABEL_H + maxNeuronH + SUB_H + PAD_BOT;

  // Y-centre of the neuron area (shared across all layers)
  const neuronAreaTop = PAD_TOP + LABEL_H;
  const centerY = neuronAreaTop + maxNeuronH / 2;

  // ── Compute per-layer layouts ────────────────────────────────────────────
  const layouts: LayerLayout[] = layers.map((def, i) => {
    const cx = PAD_X + i * H_SPACE;
    const slots = getSlots(def.units);
    const areaH = neuronAreaHeight(def.units);
    const startY = centerY - areaH / 2 + R; // y of first neuron centre

    const slotPositions = slots.map((kind, si) => ({ y: startY + si * SLOT, kind }));
    const neuronYs = slotPositions.filter((s) => s.kind === 'neuron').map((s) => s.y);

    return {
      ...def,
      cx,
      slots: slotPositions,
      neuronYs,
      palette: PALETTE[def.kind],
    };
  });

  // ── Build connection lines ───────────────────────────────────────────────
  const connections: React.ReactElement[] = [];
  for (let li = 0; li < layouts.length - 1; li++) {
    const A = layouts[li];
    const B = layouts[li + 1];
    const nConns = A.neuronYs.length * B.neuronYs.length;
    // Opacity decreases gracefully as connection count grows
    const opacity = Math.max(0.07, Math.min(0.55, 7 / nConns));
    const strokeW = nConns > 25 ? 0.7 : nConns > 9 ? 1 : 1.4;

    A.neuronYs.forEach((yA, ai) => {
      B.neuronYs.forEach((yB, bi) => {
        connections.push(
          <line
            key={`conn-${li}-${ai}-${bi}`}
            x1={A.cx + R}
            y1={yA}
            x2={B.cx - R}
            y2={yB}
            stroke="#334155"
            strokeWidth={strokeW}
            strokeOpacity={opacity}
          />,
        );
      });
    });
  }

  // ── Render ───────────────────────────────────────────────────────────────
  return (
    <svg
      viewBox={`0 0 ${svgW} ${svgH}`}
      style={{ width: '100%', height: '100%', display: 'block' }}
      xmlns="http://www.w3.org/2000/svg"
      aria-label="Diagrama da arquitetura da rede neural"
    >
      {/* ── Connections (drawn first so they appear behind neurons) ── */}
      <g>{connections}</g>

      {/* ── Layers ── */}
      {layouts.map((layer, li) => {
        const { cx, slots, palette, title, sublabels } = layer;
        const sublabelStartY = neuronAreaTop + maxNeuronH + 14;

        return (
          <g key={`layer-${li}`}>
            {/* Layer title (above neurons) */}
            <text
              x={cx}
              y={PAD_TOP + 16}
              textAnchor="middle"
              fill={palette.accent}
              fontSize={12}
              fontWeight="700"
              fontFamily="system-ui, -apple-system, sans-serif"
              letterSpacing="0.3"
            >
              {title}
            </text>

            {/* Thin vertical accent line connecting title to first neuron */}
            <line
              x1={cx}
              y1={PAD_TOP + 20}
              x2={cx}
              y2={neuronAreaTop - 4}
              stroke={palette.accent}
              strokeWidth={1}
              strokeOpacity={0.4}
              strokeDasharray="3 3"
            />

            {/* Neurons / dots */}
            {slots.map((slot, si) => {
              if (slot.kind === 'dots') {
                return (
                  <text
                    key={`dots-${li}-${si}`}
                    x={cx}
                    y={slot.y + 5}
                    textAnchor="middle"
                    fill="#94a3b8"
                    fontSize={18}
                    fontFamily="system-ui, sans-serif"
                    letterSpacing="2"
                  >
                    ···
                  </text>
                );
              }
              return (
                <circle
                  key={`neuron-${li}-${si}`}
                  cx={cx}
                  cy={slot.y}
                  r={R}
                  fill={palette.fill}
                  stroke={palette.stroke}
                  strokeWidth={2}
                />
              );
            })}

            {/* Sublabels (below neurons) */}
            {sublabels.map((sub, si) => (
              <text
                key={`sub-${li}-${si}`}
                x={cx}
                y={sublabelStartY + si * 15}
                textAnchor="middle"
                fill="#475569"
                fontSize={10}
                fontFamily="system-ui, -apple-system, sans-serif"
              >
                {sub}
              </text>
            ))}
          </g>
        );
      })}
    </svg>
  );
}
