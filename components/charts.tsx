"use client";

import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FlightDetail, FlightEvent, SignalGroup } from "@/lib/types";

export const SUBSYSTEM_COLOR: Record<string, string> = {
  vibration: "#e11d48",
  attitude: "#7c3aed",
  position: "#0284c7",
  motion: "#64748b",
  propulsion: "#ea580c",
  power: "#ca8a04",
  navigation: "#059669",
};

const SERIES_COLORS = ["#0f172a", "#0ea5e9", "#f97316", "#a855f7", "#10b981", "#e11d48"];
const SIG_COLORS = ["#0ea5e9", "#f97316", "#10b981", "#a855f7", "#e11d48", "#ca8a04", "#64748b", "#14b8a6", "#f43f5e", "#84cc16"];
export const sigColor = (i: number) => SIG_COLORS[i % SIG_COLORS.length];

const fmtT = (t: number) => `${Math.round(t)}s`;
const axis = { fontSize: 10, fill: "#64748b" };

function zip(t: number[], series: Record<string, (number | null)[]>) {
  return t.map((ti, i) => {
    const row: Record<string, number | null> = { t: ti };
    for (const [k, v] of Object.entries(series)) row[k] = v[i];
    return row;
  });
}

/** Time-series plot of one signal group, with optional event bands and zoom. */
export function SignalPlot({
  group,
  name,
  height = 150,
  domain,
  events = [],
  highlight,
  compact,
}: {
  group: SignalGroup;
  name: string;
  height?: number;
  domain?: [number, number] | null;
  events?: FlightEvent[];
  highlight?: string | null;
  compact?: boolean;
}) {
  if (group.error) return <div className="text-xs text-slate-500">{name}: {group.error}</div>;
  const keys = Object.keys(group.series);
  const data = zip(group.t, group.series);
  return (
    <div>
      <div className="mb-1 flex items-baseline gap-3 text-[11px]">
        <span className="font-semibold text-slate-700">{name}</span>
        <span className="text-slate-400">{group.unit}</span>
        <span className="ml-auto flex flex-wrap gap-2">
          {keys.map((k, i) => (
            <span key={k} className="flex items-center gap-1 text-slate-500">
              <span className="h-[2px] w-3" style={{ background: SERIES_COLORS[i % SERIES_COLORS.length], opacity: k.endsWith("_sp") ? 0.6 : 1 }} />
              {k}
            </span>
          ))}
        </span>
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: compact ? -24 : -12 }}>
          <CartesianGrid stroke="#f1f5f9" vertical={false} />
          <XAxis dataKey="t" type="number" domain={domain ?? ["dataMin", "dataMax"]} allowDataOverflow tick={axis} tickFormatter={fmtT} />
          <YAxis tick={axis} width={48} />
          {events.map((e) => (
            <ReferenceArea key={e.id} x1={e.t0} x2={e.t1} fill={SUBSYSTEM_COLOR[e.subsystem]} fillOpacity={e.id === highlight ? 0.22 : 0.08} ifOverflow="hidden" />
          ))}
          <Tooltip
            isAnimationActive={false}
            labelFormatter={(t) => `t = ${Number(t).toFixed(1)} s`}
            formatter={(v) => (typeof v === "number" ? v.toFixed(3) : v)}
            contentStyle={{ fontSize: 11, borderRadius: 8 }}
          />
          {keys.map((k, i) => (
            <Line
              key={k}
              dataKey={k}
              dot={false}
              isAnimationActive={false}
              strokeWidth={1.3}
              stroke={SERIES_COLORS[i % SERIES_COLORS.length]}
              strokeDasharray={k.endsWith("_sp") ? "4 3" : undefined}
              connectNulls={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Anomaly score over the flight, threshold line, events shaded. */
export function ScoreTimeline({
  flight,
  height = 120,
  domain,
  highlight,
  onSelect,
}: {
  flight: FlightDetail;
  height?: number;
  domain?: [number, number] | null;
  highlight?: string | null;
  onSelect?: (e: FlightEvent) => void;
}) {
  const data = flight.timeline.t.map((t, i) => ({ t, score: flight.timeline.score[i] }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -12 }}>
        <CartesianGrid stroke="#f1f5f9" vertical={false} />
        <XAxis dataKey="t" type="number" domain={domain ?? ["dataMin", "dataMax"]} allowDataOverflow tick={axis} tickFormatter={fmtT} />
        <YAxis tick={axis} width={48} scale="sqrt" domain={[0, "auto"]} />
        {flight.events.map((e) => (
          <ReferenceArea
            key={e.id}
            x1={e.t0}
            x2={e.t1}
            fill={SUBSYSTEM_COLOR[e.subsystem]}
            fillOpacity={e.id === highlight ? 0.35 : 0.15}
            ifOverflow="hidden"
            onClick={() => onSelect?.(e)}
            style={{ cursor: onSelect ? "pointer" : undefined }}
          />
        ))}
        <ReferenceLine y={flight.threshold} stroke="#e11d48" strokeDasharray="4 3" ifOverflow="extendDomain" />
        <Tooltip isAnimationActive={false} labelFormatter={(t) => `t = ${Number(t).toFixed(0)} s`} formatter={(v) => (typeof v === "number" ? v.toFixed(2) : v)} contentStyle={{ fontSize: 11, borderRadius: 8 }} />
        <Area dataKey="score" type="monotone" stroke="#0f172a" fill="#0f172a" fillOpacity={0.08} strokeWidth={1.2} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

/** Stacked signature exposures over the flight (the NMF view of the same flight). */
export function ExposureTimeline({ flight, height = 110, domain }: { flight: FlightDetail; height?: number; domain?: [number, number] | null }) {
  const keys = Object.keys(flight.timeline.exposures);
  const data = flight.timeline.t.map((t, i) => {
    const row: Record<string, number> = { t };
    let sum = 0;
    for (const k of keys) sum += flight.timeline.exposures[k][i] ?? 0;
    for (const k of keys) row[k] = sum > 0 ? (flight.timeline.exposures[k][i] ?? 0) / sum : 0;
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -12 }} stackOffset="expand">
        <XAxis dataKey="t" type="number" domain={domain ?? ["dataMin", "dataMax"]} allowDataOverflow tick={axis} tickFormatter={fmtT} />
        <YAxis tick={axis} width={48} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
        <Tooltip isAnimationActive={false} labelFormatter={(t) => `t = ${Number(t).toFixed(0)} s`} formatter={(v) => (typeof v === "number" ? `${(v * 100).toFixed(0)}%` : v)} contentStyle={{ fontSize: 11, borderRadius: 8 }} />
        {keys.map((k, i) => (
          <Area key={k} dataKey={k} stackId="1" type="step" stroke="none" fill={sigColor(i)} fillOpacity={0.75} isAnimationActive={false} />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}

/** Top-down flight path in the EKF local frame (metres from takeoff), events marked. */
export function Trajectory({ flight, size = 260, highlight }: { flight: FlightDetail; size?: number; highlight?: string | null }) {
  const { x, y, t } = flight.trajectory;
  const pts = x.map((xi, i) => ({ e: y[i], n: xi, t: t[i] })).filter((p) => p.e != null && p.n != null);
  if (pts.length < 2) return <div className="text-xs text-slate-500">No position data</div>;
  const es = pts.map((p) => p.e), ns = pts.map((p) => p.n);
  const minE = Math.min(...es), maxE = Math.max(...es), minN = Math.min(...ns), maxN = Math.max(...ns);
  const span = Math.max(maxE - minE, maxN - minN, 1);
  const pad = 14;
  const sx = (e: number) => pad + ((e - minE) / span) * (size - 2 * pad);
  const sy = (n: number) => size - pad - ((n - minN) / span) * (size - 2 * pad);
  const path = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.e).toFixed(1)},${sy(p.n).toFixed(1)}`).join(" ");
  const at = (tt: number) => pts.reduce((best, p) => (Math.abs(p.t - tt) < Math.abs(best.t - tt) ? p : best), pts[0]);
  return (
    <svg width="100%" viewBox={`0 0 ${size} ${size}`} className="rounded-xl bg-slate-50">
      <path d={path} fill="none" stroke="#334155" strokeWidth={1.2} strokeLinejoin="round" />
      <circle cx={sx(pts[0].e)} cy={sy(pts[0].n)} r={4} fill="#10b981" />
      {flight.events.map((ev) => {
        const p = at(ev.t_peak);
        return (
          <circle key={ev.id} cx={sx(p.e)} cy={sy(p.n)} r={ev.id === highlight ? 7 : 5} fill={SUBSYSTEM_COLOR[ev.subsystem]} fillOpacity={0.85} stroke="white" strokeWidth={1.5}>
            <title>{`${ev.id} · ${ev.subsystem}`}</title>
          </circle>
        );
      })}
      <text x={size - pad} y={size - 4} textAnchor="end" fontSize={9} fill="#94a3b8">{`${Math.round(span)} m`}</text>
      <text x={pad} y={12} fontSize={9} fill="#94a3b8">N ↑</text>
    </svg>
  );
}

/** Horizontal bars: a signature's weight per channel, coloured by subsystem. */
export function WeightBars({ weights, channels, max = 10 }: { weights: Record<string, number>; channels: { name: string; subsystem: string }[]; max?: number }) {
  const sub = Object.fromEntries(channels.map((c) => [c.name, c.subsystem]));
  const top = Object.entries(weights).sort((a, b) => b[1] - a[1]).slice(0, max);
  const hi = top[0]?.[1] || 1;
  return (
    <div className="space-y-1">
      {top.map(([k, v]) => (
        <div key={k} className="grid grid-cols-[150px_1fr] items-center gap-2 text-[11px]">
          <span className="truncate font-mono text-slate-600" title={k}>{k}</span>
          <div className="h-2 rounded-full bg-slate-100">
            <div className="h-full rounded-full" style={{ width: `${(v / hi) * 100}%`, background: SUBSYSTEM_COLOR[sub[k]] }} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function SubsystemDot({ s }: { s: string }) {
  return <span className="inline-block h-2 w-2 rounded-full" style={{ background: SUBSYSTEM_COLOR[s] ?? "#94a3b8" }} />;
}
