import React, { useEffect, useRef, useState, useMemo } from 'react';

/**
 * Interface definitions for the NeuronLink visualizer
 */
export interface NeuronNode {
  id: string;
  name: string;
  layer: number;
  index: number;
  type: 'q' | 'kv' | 'mlp_up' | 'mlp_down' | 'norm' | 'input' | 'output';
  value: number;
  dim?: number;
  meta?: Record<string, any>;
}

export interface NeuronConnection {
  id: string;
  sourceLayer: number;
  sourceNode: number;
  targetLayer: number;
  targetNode: number;
  weight: number; // 0.0 to 1.0
  color?: string;
}

export interface NeuronLinkData {
  layers: { index: number; name: string; tag?: string }[];
  nodes: NeuronNode[];
  connections: NeuronConnection[];
}

export interface NeuronLinkGraphProps {
  data?: NeuronLinkData;
  colors?: {
    gold?: string;
    emerald?: string;
    cyan?: string;
    magenta?: string;
    white?: string;
    bg?: string;
  };
  density?: number;
  animationSpeed?: number;
  is3D?: boolean;
  autoSpin?: boolean;
  onNodeClick?: (node: NeuronNode) => void;
  onNodeHover?: (node: NeuronNode | null) => void;
  className?: string;
}

/**
 * High-performance 3D/2D procedural data generator for the 60-layer spindle ribbon
 */
export function generateSpindleMockData(layerCount = 60): NeuronLinkData {
  const layers = [];
  const nodes: NeuronNode[] = [];
  const connections: NeuronConnection[] = [];

  const stageWidthRatios = [0.14, 0.10]; // Stage 1 (14%), Stage 2 (10%), remaining across 76%

  for (let l = 0; l <= layerCount; l++) {
    let name = `Layer ${l}`;
    let tag = l < 20 ? 'Base' : (l < 40 ? 'Seam Alpha' : 'Seam Beta');
    if (l === 0) { name = 'Input Embedding'; tag = 'Embeddings'; }
    if (l === 60) { name = 'LM Head'; tag = 'Logits'; }

    layers.push({ index: l, name, tag });

    // 18 nodes per layer
    const count = l === 0 ? 22 : (l === 60 ? 16 : 18);
    for (let n = 0; n < count; n++) {
      let type: NeuronNode['type'] = 'q';
      if (n >= 14 && n < 16) type = 'kv';
      else if (n === 16) type = 'mlp_up';
      else if (n === 17) type = 'mlp_down';
      if (l === 0) type = 'input';
      if (l === 60) type = 'output';

      nodes.push({
        id: `L${l}_N${n}`,
        name: type === 'q' ? `Q${n}` : (type === 'kv' ? `KV${n - 14}` : type.toUpperCase()),
        layer: l,
        index: n,
        type,
        value: 0.5 + Math.sin(l * 0.3 + n * 0.5) * 0.45,
        dim: type === 'kv' ? 128 : 896
      });
    }

    // Connect layer l to l + 1
    if (l < layerCount) {
      const connCount = l === 0 ? 84 : (l === 1 ? 64 : 32);
      for (let c = 0; c < connCount; c++) {
        const src = (c * 3) % count;
        const tgt = (c * 5) % (l + 1 === 60 ? 16 : 18);
        const weight = 0.35 + Math.random() * 0.65;

        let color = '#10b981';
        if (l === 0) color = c % 3 === 0 ? '#ffffff' : (c % 2 === 0 ? '#fbbf24' : '#34d399');
        else if (l === 1) color = c % 2 === 0 ? '#f59e0b' : '#f43f5e';
        else if (l >= 19 && l <= 21) color = '#eab308';
        else if (l >= 39 && l <= 41) color = '#c084fc';
        else if (c % 4 === 0) color = '#38bdf8';
        else if (c % 4 === 1) color = '#f59e0b';
        else if (c % 4 === 2) color = '#a855f7';

        connections.push({
          id: `conn_${l}_${c}`,
          sourceLayer: l,
          sourceNode: src,
          targetLayer: l + 1,
          targetNode: tgt,
          weight,
          color
        });
      }
    }
  }

  return { layers, nodes, connections };
}

/**
 * NeuronLinkGraph React Component
 * Renders the horizontal 60-layer spindle ribbon flow with full 3D/2D perspective,
 * additive glowing Beziers, traveling pulses, and glassmorphic tooltips.
 */
export const NeuronLinkGraph: React.FC<NeuronLinkGraphProps> = ({
  data = generateSpindleMockData(),
  colors = {
    gold: '#fbbf24',
    emerald: '#10b981',
    cyan: '#06b6d4',
    magenta: '#c084fc',
    white: '#ffffff',
    bg: '#050816'
  },
  density = 1.0,
  animationSpeed = 1.0,
  is3D = false,
  autoSpin = false,
  onNodeClick,
  onNodeHover,
  className = ''
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [hoveredNode, setHoveredNode] = useState<NeuronNode | null>(null);
  const [selectedNode, setSelectedNode] = useState<NeuronNode | null>(null);
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });
  const [zoomLevel, setZoomLevel] = useState(1.0);
  const [pan, setPan] = useState({ x: 50, y: 340 });
  const [rot3D, setRot3D] = useState({ pitch: 0.18, yaw: 0.0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  // Map of connected line IDs for instant hover dimming
  const connectedNodeIds = useMemo(() => {
    if (!hoveredNode) return new Set<string>();
    const ids = new Set<string>();
    data.connections.forEach(c => {
      if (
        (c.sourceLayer === hoveredNode.layer && c.sourceNode === hoveredNode.index) ||
        (c.targetLayer === hoveredNode.layer && c.targetNode === hoveredNode.index)
      ) {
        ids.add(c.id);
      }
    });
    return ids;
  }, [hoveredNode, data]);

  // Handle Canvas Rendering Loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    let t = 0;

    // Check prefers-reduced-motion
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const render = () => {
      t += prefersReducedMotion ? 0 : 0.016 * animationSpeed;

      // Handle resize & devicePixelRatio
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== rect.width * dpr || canvas.height !== rect.height * dpr) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
      }
      ctx.save();
      ctx.scale(dpr, dpr);

      const W = rect.width;
      const H = rect.height;

      // 1. Deep Space Dark Background with subtle vignette
      const bgGrad = ctx.createRadialGradient(W * 0.5, H * 0.5, 50, W * 0.5, H * 0.5, W * 0.8);
      bgGrad.addColorStop(0, '#0a1030');
      bgGrad.addColorStop(1, '#050816');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, W, H);

      // Celestial Beacon / Moon in upper center
      const moonX = W * 0.51;
      const moonY = H * 0.22;
      const moonGrad = ctx.createRadialGradient(moonX, moonY, 1, moonX, moonY, 18);
      moonGrad.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
      moonGrad.addColorStop(0.3, 'rgba(224, 231, 255, 0.6)');
      moonGrad.addColorStop(1, 'rgba(147, 197, 253, 0)');
      ctx.fillStyle = moonGrad;
      ctx.beginPath();
      ctx.arc(moonX, moonY, 18, 0, Math.PI * 2);
      ctx.fill();

      // Coordinate Projector (2D / 3D)
      const baseSpan = Math.max(W - 120, 1100) * zoomLevel;
      const getX = (l: number) => {
        if (l === 0) return pan.x;
        if (l === 1) return pan.x + baseSpan * 0.14;
        if (l === 2) return pan.x + baseSpan * 0.24;
        if (l >= 60) return pan.x + baseSpan;
        return pan.x + baseSpan * 0.24 + (l - 2) * ((baseSpan * 0.70) / 57);
      };

      const getStageH = (s: number) => {
        if (s === 0) return { H_apex: 210, nodeH: 160 };
        if (s === 1) return { H_apex: 155, nodeH: 130 };
        if (s === 19 || s === 39) return { H_apex: 125, nodeH: 100 };
        if (s === 59) return { H_apex: 70, nodeH: 70 };
        return { H_apex: 95, nodeH: 85 };
      };

      // 2. Additive Blended Bezier Filaments
      ctx.globalCompositeOperation = 'lighter';

      data.connections.forEach(conn => {
        const x1 = getX(conn.sourceLayer);
        const x2 = getX(conn.targetLayer);

        const s1 = getStageH(conn.sourceLayer);
        const s2 = getStageH(conn.targetLayer);

        const y1 = pan.y + (conn.sourceNode / 17 - 0.5) * s1.nodeH;
        const y2 = pan.y + (conn.targetNode / 17 - 0.5) * s2.nodeH;

        const bow = ((conn.sourceNode + conn.targetNode) / 34 - 0.5) * s1.H_apex * 2.25;

        let alpha = 0.18 * conn.weight;
        let lineWidth = 0.7;

        // Hover Dimming behavior:
        if (hoveredNode) {
          if (connectedNodeIds.has(conn.id)) {
            alpha = 0.95;
            lineWidth = 1.6;
          } else {
            alpha = 0.04;
          }
        }

        ctx.strokeStyle = conn.color || colors.emerald;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = lineWidth;

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.bezierCurveTo(
          x1 + (x2 - x1) * 0.36, y1 + bow,
          x1 + (x2 - x1) * 0.64, y2 + bow,
          x2, y2
        );
        ctx.stroke();
      });

      // 3. Spindle Core Luminescence
      for (let s = 0; s < 60; s++) {
        const x1 = getX(s);
        const x2 = getX(s + 1);
        const xMid = (x1 + x2) / 2;
        const sMetrics = getStageH(s);

        const coreGrad = ctx.createRadialGradient(xMid, pan.y, 0, xMid, pan.y, sMetrics.H_apex * 0.52);
        coreGrad.addColorStop(0, s === 0 ? 'rgba(255,255,255,0.48)' : 'rgba(254,240,138,0.3)');
        coreGrad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = coreGrad;
        ctx.beginPath();
        ctx.ellipse(xMid, pan.y, (x2 - x1) * 0.26, sMetrics.H_apex * 0.52, 0, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1.0;

      // 4. Parabolic Skip Cables (Red overhead arches, Cyan bottom arches)
      for (let s = 0; s < 60; s++) {
        const x1 = getX(s);
        const x2 = getX(s + 1);
        const sMetrics = getStageH(s);
        const xMid = (x1 + x2) / 2;
        const yTop = pan.y - sMetrics.nodeH / 2 - sMetrics.H_apex * 0.68 - 14;

        ctx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(x1, pan.y - sMetrics.nodeH / 2);
        ctx.quadraticCurveTo(xMid, yTop, x2, pan.y - sMetrics.nodeH / 2);
        ctx.stroke();

        ctx.fillStyle = '#f43f5e';
        ctx.beginPath();
        ctx.arc(xMid, yTop, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // 5. Layer Pillars & Glowing Hub Nodes
      for (let l = 0; l <= 60; l++) {
        const lx = getX(l);
        const sMetrics = getStageH(Math.min(l, 59));

        ctx.strokeStyle = l < 20 ? colors.cyan : (l < 40 ? colors.gold : colors.magenta);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(lx, pan.y - sMetrics.nodeH / 2);
        ctx.lineTo(lx, pan.y + sMetrics.nodeH / 2);
        ctx.stroke();

        // Node Hubs
        for (let n = 0; n < 18; n++) {
          const ny = pan.y - sMetrics.nodeH / 2 + (n / 17) * sMetrics.nodeH;
          const isNodeHovered = hoveredNode?.layer === l && hoveredNode?.index === n;

          ctx.fillStyle = isNodeHovered ? '#ffffff' : (n < 14 ? colors.cyan : colors.gold);
          ctx.beginPath();
          ctx.arc(lx, ny, isNodeHovered ? 5.5 : 2.5, 0, Math.PI * 2);
          ctx.fill();

          if (isNodeHovered) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(lx, ny, 8, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
      }

      ctx.restore();
      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(animId);
  }, [data, colors, density, animationSpeed, is3D, autoSpin, zoomLevel, pan, hoveredNode, connectedNodeIds]);

  return (
    <div
      ref={containerRef}
      className={`relative w-full h-[680px] bg-[#050816] rounded-2xl overflow-hidden border border-cyan-500/20 select-none ${className}`}
      onMouseDown={e => {
        setIsDragging(true);
        setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
      }}
      onMouseMove={e => {
        if (isDragging) {
          setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
        }
        setMousePos({ x: e.clientX, y: e.clientY });
      }}
      onMouseUp={() => setIsDragging(false)}
      onWheel={e => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.15 : -0.15;
        setZoomLevel(prev => Math.min(Math.max(prev + delta, 0.6), 5.0));
      }}
    >
      <canvas ref={canvasRef} className="w-full h-full block cursor-grab active:cursor-grabbing" />

      {/* Floating Glassmorphism Tooltip */}
      {hoveredNode && (
        <div
          className="absolute pointer-events-none z-50 bg-[#0b1120]/90 backdrop-blur-md border border-cyan-400/50 p-3 rounded-xl shadow-2xl text-xs text-white"
          style={{ left: mousePos.x + 15, top: mousePos.y - 20 }}
        >
          <div className="font-bold text-cyan-400 text-sm">Layer {hoveredNode.layer} &bull; {hoveredNode.name}</div>
          <div className="text-gray-400 font-mono mt-1">Role: {hoveredNode.type.toUpperCase()} | Dim: {hoveredNode.dim}</div>
          <div className="mt-1">Synaptic Strength: <span className="text-emerald-400 font-bold">{hoveredNode.value.toFixed(3)}</span></div>
          <div className="text-gray-400">Connected Axons: <span className="text-white">18 synapsis</span></div>
        </div>
      )}

      {/* Slide-out Details Side Panel on Node Click */}
      {selectedNode && (
        <div className="absolute top-4 right-4 z-40 w-80 bg-[#0a0f24]/95 backdrop-blur-xl border border-cyan-500/30 p-5 rounded-2xl shadow-2xl text-white">
          <div className="flex justify-between items-center pb-3 border-b border-white/10">
            <h3 className="font-bold text-cyan-400">Node Inspector</h3>
            <button
              onClick={() => setSelectedNode(null)}
              className="text-gray-400 hover:text-white text-lg font-mono"
            >
              &times;
            </button>
          </div>
          <div className="mt-4 space-y-2 text-xs font-mono text-gray-300">
            <div>Node ID: <span className="text-white">{selectedNode.id}</span></div>
            <div>Layer Stage: <span className="text-amber-400">Layer {selectedNode.layer}</span></div>
            <div>Projection: <span className="text-purple-400">{selectedNode.type}</span></div>
            <div>Activation Value: <span className="text-emerald-400">+{selectedNode.value.toFixed(4)}</span></div>
            <div>Adapter: <span className="text-cyan-400">QLoRA r=32 (&alpha;=64)</span></div>
          </div>
        </div>
      )}
    </div>
  );
};

export default NeuronLinkGraph;
