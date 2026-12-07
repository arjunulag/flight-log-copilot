"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Benchmark, FlightDetail, FlightSummary, SignalGroupName, Signals, Signatures } from "@/lib/types";
import { SIGNAL_GROUPS } from "@/lib/types";
import { ExposureTimeline, ScoreTimeline, SignalPlot, SubsystemDot, SUBSYSTEM_COLOR, Trajectory, WeightBars, sigColor } from "@/components/charts";
import { useDashboard, type View } from "@/components/store";

/* ------------------------------------------------------------ pieces */

export function Panel({ title, kicker, children, className = "" }: { title: string; kicker?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-slate-200 bg-white p-4 ${className}`}>
      <header className="mb-3 flex items-baseline justify-between gap-3">
        <h2 className="text-[13px] font-semibold tracking-tight text-slate-900">{title}</h2>
        {kicker && <span className="text-[11px] text-slate-500">{kicker}</span>}
      </header>
      {children}
    </section>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3">
      <div className="text-[10px] font-medium uppercase tracking-[0.12em] text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums tracking-tight text-slate-900">{value}</div>
      {sub && <div className="truncate text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}

export function Skeleton({ h }: { h: number }) {
  return <div className="animate-pulse rounded-xl bg-slate-100" style={{ height: h }} />;
}

function useFetch<T>(path: string | null, body?: unknown) {
  const key = path ? path + JSON.stringify(body ?? null) : null;
  const [state, setState] = useState<{ key: string; data?: T; error?: string } | null>(null);
  useEffect(() => {
    if (!path || !key) return;
    let live = true;
    api<T>(path, body)
      .then((data) => live && setState({ key, data }))
      .catch((e) => live && setState({ key, error: String(e?.message ?? e) }));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return state && state.key === key ? state : null;
}

export const fmtDur = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s` : `${Math.round(s)}s`);

/* ------------------------------------------------------------ fleet */

export function FlightTable({ flights, onOpen, compact }: { flights: FlightSummary[]; onOpen: (id: string) => void; compact?: boolean }) {
  return (
    <table className="w-full text-left text-[12px]">
      <thead className="text-[10px] uppercase tracking-wider text-slate-500">
        <tr>
          <th className="py-1.5 font-medium">Flight</th>
          <th className="font-medium">Flight controller</th>
          {!compact && <th className="font-medium">Firmware</th>}
          <th className="font-medium">Airborne</th>
          {!compact && <th className="font-medium">Modes</th>}
          <th className="text-right font-medium">Events</th>
          <th className="text-right font-medium">Peak</th>
          {!compact && <th className="text-right font-medium">PX4 warn.</th>}
        </tr>
      </thead>
      <tbody>
        {flights.map((f) => (
          <tr key={f.id} onClick={() => onOpen(f.id)} className="cursor-pointer border-t border-slate-100 hover:bg-sky-50/60">
            <td className="py-1.5 font-mono text-[11px] text-sky-700">{f.short_id}</td>
            <td className="max-w-[160px] truncate">{f.hardware}</td>
            {!compact && <td className="text-slate-500">{f.firmware.split(" ")[0]}</td>}
            <td className="tabular-nums">{fmtDur(f.airborne_s)}</td>
            {!compact && <td className="max-w-[180px] truncate text-slate-500">{f.modes.join(", ")}</td>}
            <td className="text-right tabular-nums">
              <span className="inline-flex items-center gap-1">
                {Object.keys(f.event_subsystems).map((s) => <SubsystemDot key={s} s={s} />)}
                <span className="ml-1">{f.n_events}</span>
              </span>
            </td>
            <td className="text-right tabular-nums">{f.peak_score?.toFixed(1)}</td>
            {!compact && <td className="text-right tabular-nums text-slate-500">{f.n_px4_warnings}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function FleetView() {
  const { fleet, openFlight } = useDashboard();
  const [sort, setSort] = useState("peak_score");
  const list = useFetch<{ flights: FlightSummary[] }>("flights", { sort_by: sort, limit: 100 });
  const maxSub = Math.max(1, ...Object.values(fleet?.events_by_subsystem ?? {}));
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Flights" value={fleet ? String(fleet.n_flights) : "…"} sub="public PX4 quadrotor logs" />
        <Stat label="Airborne" value={fleet ? `${fleet.airborne_hours.toFixed(1)} h` : "…"} sub={fleet ? `${fleet.n_windows.toLocaleString()} 2-s windows` : undefined} />
        <Stat label="Flight controllers" value={fleet ? String(Object.keys(fleet.hardware).length) : "…"} sub={fleet ? Object.keys(fleet.hardware).slice(0, 3).join(", ") : undefined} />
        <Stat label="Events" value={fleet ? String(fleet.n_events) : "…"} sub={fleet ? `in ${fleet.flights_with_events} flights · threshold ${fleet.detector.threshold}` : undefined} />
      </div>
      <div className="grid gap-4 lg:grid-cols-[1fr_2.2fr]">
        <Panel title="Events by subsystem" kicker="what went unusual">
          {fleet ? (
            <div className="space-y-2">
              {Object.entries(fleet.events_by_subsystem).map(([s, n]) => (
                <div key={s} className="grid grid-cols-[84px_1fr_24px] items-center gap-2 text-[12px]">
                  <span className="flex items-center gap-1.5"><SubsystemDot s={s} />{s}</span>
                  <div className="h-2 rounded-full bg-slate-100"><div className="h-full rounded-full" style={{ width: `${(n / maxSub) * 100}%`, background: SUBSYSTEM_COLOR[s] }} /></div>
                  <span className="text-right tabular-nums text-slate-500">{n}</span>
                </div>
              ))}
              <p className="pt-2 text-[11px] leading-relaxed text-slate-500">
                Each channel is compared with the same flight&apos;s own normal level, so a noisy racer and a smooth survey drone are judged on their own terms.
              </p>
            </div>
          ) : <Skeleton h={180} />}
        </Panel>
        <Panel
          title="Flights"
          kicker={
            <select value={sort} onChange={(e) => setSort(e.target.value)} className="rounded-md border border-slate-200 bg-white px-1.5 py-0.5 text-[11px]">
              <option value="peak_score">sort: peak score</option>
              <option value="n_events">sort: events</option>
              <option value="airborne_s">sort: airborne time</option>
              <option value="n_px4_warnings">sort: PX4 warnings</option>
            </select>
          }
        >
          <div className="max-h-[520px] overflow-y-auto">{list?.data ? <FlightTable flights={list.data.flights} onOpen={openFlight} /> : <Skeleton h={300} />}</div>
        </Panel>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ flight */

function SignalPanel({ flight }: { flight: FlightDetail }) {
  const { groups, setGroups, window, setWindow, eventId } = useDashboard();
  const sig = useFetch<Signals>("signals", { flight: flight.id, groups, t0: window?.[0], t1: window?.[1], max_points: 700 });
  const toggle = (g: SignalGroupName) => setGroups(groups.includes(g) ? groups.filter((x) => x !== g) : [...groups, g].slice(-4));
  return (
    <Panel
      title="Signals"
      kicker={window ? <button className="text-sky-700 hover:underline" onClick={() => setWindow(null)}>{`${Math.round(window[0])}–${Math.round(window[1])} s · reset zoom`}</button> : "whole flight"}
    >
      <div className="mb-3 flex flex-wrap gap-1.5">
        {SIGNAL_GROUPS.map((g) => (
          <button key={g} onClick={() => toggle(g)} className={`rounded-full border px-2.5 py-0.5 text-[11px] ${groups.includes(g) ? "border-slate-900 bg-slate-900 text-white" : "border-slate-300 text-slate-600 hover:border-slate-500"}`}>
            {g}
          </button>
        ))}
      </div>
      <div className="space-y-4">
        {sig?.data
          ? groups.map((g) => sig.data!.groups[g] && <SignalPlot key={g} name={g} group={sig.data!.groups[g]} domain={window} events={flight.events} highlight={eventId} />)
          : groups.map((g) => <Skeleton key={g} h={150} />)}
        {sig?.error && <div className="text-xs text-red-700">{sig.error}</div>}
      </div>
    </Panel>
  );
}

function FlightView() {
  const { flight, flightError, flightId, window, setWindow, eventId, focusEvent } = useDashboard();
  if (!flightId) return <p className="text-sm text-slate-500">Pick a flight from the fleet, or ask the copilot to open one.</p>;
  if (flightError) return <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">{flightError}</div>;
  if (!flight) return <Skeleton h={400} />;
  const sigs = Object.keys(flight.timeline.exposures);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 className="font-mono text-lg font-semibold text-slate-900">{flight.short_id}</h2>
        <span className="text-sm text-slate-600">{flight.hardware}</span>
        <span className="text-sm text-slate-500">{flight.firmware}</span>
        <span className="text-sm text-slate-500">{fmtDur(flight.airborne_s)} airborne</span>
        <span className="text-sm text-slate-500">{flight.modes.join(" → ")}</span>
        <a className="ml-auto text-[11px] text-sky-700 hover:underline" href={`https://review.px4.io/plot_app?log=${flight.id}`} target="_blank" rel="noreferrer">open in PX4 Flight Review ↗</a>
      </div>
      <div className="grid gap-4 lg:grid-cols-[280px_1fr]">
        <Panel title="Path (top-down)" kicker="local frame">
          <Trajectory flight={flight} highlight={eventId} />
        </Panel>
        <div className="space-y-4">
          <Panel title="Anomaly score" kicker={`dashed = event threshold ${flight.threshold}`}>
            <ScoreTimeline flight={flight} domain={window} highlight={eventId} onSelect={(e) => focusEvent(e.id)} />
          </Panel>
          <Panel title="Signature mix" kicker={<span className="flex flex-wrap gap-2">{sigs.map((s, i) => <span key={s} className="flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: sigColor(i) }} />{s}</span>)}</span>}>
            <ExposureTimeline flight={flight} domain={window} />
          </Panel>
        </div>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title={`Events (${flight.events.length})`} kicker="click to zoom">
          {flight.events.length ? (
            <div className="space-y-1.5">
              {flight.events.map((e) => (
                <button key={e.id} onClick={() => focusEvent(e.id)} className={`flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[12px] hover:bg-slate-50 ${e.id === eventId ? "bg-sky-50" : ""}`}>
                  <SubsystemDot s={e.subsystem} />
                  <span className="font-mono text-[11px] text-slate-500">{e.id}</span>
                  <span className="font-medium">{e.subsystem}</span>
                  <span className="truncate text-slate-500">{e.top_channels.slice(0, 2).map((c) => c.channel).join(", ")}</span>
                  <span className="ml-auto tabular-nums text-slate-500">{Math.round(e.t0)}–{Math.round(e.t1)}s · {e.peak_score.toFixed(1)}</span>
                </button>
              ))}
            </div>
          ) : <p className="text-[12px] text-slate-500">No events: nothing in this flight stood out from its own normal behaviour.</p>}
        </Panel>
        <Panel title="PX4 warnings in flight" kicker="logged by the autopilot itself">
          {flight.px4_messages.length ? (
            <div className="max-h-48 space-y-1 overflow-y-auto font-mono text-[11px]">
              {flight.px4_messages.map((m, i) => (
                <button key={i} onClick={() => setWindow([Math.max(0, m.t - 20), m.t + 20])} className="block w-full truncate text-left hover:bg-slate-50" title={m.text}>
                  <span className="tabular-nums text-slate-400">{m.t.toFixed(0).padStart(4)}s </span>
                  <span className={m.level === "WARNING" ? "text-amber-700" : "text-red-700"}>{m.text}</span>
                </button>
              ))}
            </div>
          ) : <p className="text-[12px] text-slate-500">None.</p>}
        </Panel>
      </div>
      <SignalPanel flight={flight} />
    </div>
  );
}

/* ------------------------------------------------------------ signatures */

function SignaturesView() {
  const s = useFetch<Signatures>("signatures");
  if (!s?.data) return <Skeleton h={400} />;
  const d = s.data;
  return (
    <div className="space-y-4">
      <Panel title="How the signatures were found" kicker={`K = ${d.k}`}>
        <p className="max-w-3xl text-[12px] leading-relaxed text-slate-600">
          Every 2-s window of every flight is a vector of 46 non-negative telemetry channels. Non-negative matrix factorisation explains each window
          as an additive mix of a few <em>signatures</em>, exactly how mutational-signature analysis explains a tumour&apos;s mutations. K is the
          largest number of signatures that stays reproducible when the fleet is bootstrapped (worst-matched signature cosine ≥ 0.85).
        </p>
        <div className="mt-3 flex flex-wrap gap-2 text-[11px] tabular-nums">
          {d.k_selection.map((r) => (
            <span key={r.k} className={`rounded-md px-2 py-1 ${r.k === d.k ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-600"}`}>
              K={r.k} · stability {r.stability.toFixed(2)} · error {r.rel_error.toFixed(2)}
            </span>
          ))}
        </div>
      </Panel>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {d.signatures.map((g, i) => (
          <Panel key={g.id} title={`${g.id} · ${g.name}`} kicker={<span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: sigColor(i) }} />}>
            <WeightBars weights={g.weights} channels={d.channels} />
            <div className="mt-2 text-[11px] text-slate-500">Strongest in flights {g.highest_flights.join(", ")}</div>
          </Panel>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ benchmark */

const METHOD_LABEL: Record<string, string> = {
  nmf_signatures: "NMF signatures",
  channel_z: "Per-channel z (used)",
  isolation_forest: "Isolation Forest",
  pca: "PCA reconstruction",
};

export function BenchmarkTable({ b, compact }: { b: Benchmark; compact?: boolean }) {
  const methods = Object.keys(b.summary);
  const best = (vals: number[], v: number) => v === Math.max(...vals);
  return (
    <table className="w-full text-[12px] tabular-nums">
      <thead className="text-[10px] uppercase tracking-wider text-slate-500">
        <tr>
          <th className="py-1 text-left font-medium">ROC AUC</th>
          {methods.map((m) => <th key={m} className="text-right font-medium">{compact ? m.split("_")[0] : METHOD_LABEL[m] ?? m}</th>)}
        </tr>
      </thead>
      <tbody>
        {Object.entries(b.faults).map(([f, row]) => {
          const vals = methods.map((m) => row[m].auc);
          return (
            <tr key={f} className="border-t border-slate-100">
              <td className="py-1 text-slate-700">{f.replace("_", " ")}</td>
              {methods.map((m) => <td key={m} className={`text-right ${best(vals, row[m].auc) ? "font-semibold text-slate-900" : "text-slate-500"}`}>{row[m].auc.toFixed(3)}</td>)}
            </tr>
          );
        })}
        {([["mean AUC", "mean_auc"], ["detected at threshold", "mean_detection_rate"], ["diagnosis correct", "mean_diagnosis_accuracy"], ["alarms / clean hour", "alarms_per_clean_hour"]] as const).map(([label, key]) => {
          const vals = methods.map((m) => b.summary[m][key]);
          const lowerBetter = key === "alarms_per_clean_hour";
          return (
            <tr key={key} className="border-t border-slate-200">
              <td className="py-1 font-medium text-slate-700">{label}</td>
              {methods.map((m) => {
                const v = b.summary[m][key];
                const isBest = lowerBetter ? v === Math.min(...vals) : best(vals, v);
                return <td key={m} className={`text-right ${isBest ? "font-semibold text-slate-900" : "text-slate-500"}`}>{key === "alarms_per_clean_hour" ? v.toFixed(1) : key === "mean_auc" ? v.toFixed(3) : `${Math.round(v * 100)}%`}</td>;
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function BenchmarkView() {
  const b = useFetch<Benchmark>("benchmark");
  if (b?.error) return <div className="text-sm text-slate-500">{b.error}</div>;
  if (!b?.data) return <Skeleton h={300} />;
  return (
    <div className="space-y-4">
      <Panel title="Fault-injection benchmark" kicker={`${b.data.n_flights} real flights · ${b.data.folds}-fold leave-flights-out`}>
        <p className="mb-3 max-w-3xl text-[12px] leading-relaxed text-slate-600">
          Public logs have no fault labels, so five physically motivated faults were injected into the raw telemetry of held-out real flights
          (prop damage, a weak motor, GNSS degradation, battery sag, control oscillation) and every detector was asked to find and diagnose them.
          Thresholds are set so each detector alarms on 1% of normal training windows. The simple calibrated per-channel detector won on AUC and
          diagnosis, so the app uses it for alarms and uses the NMF signatures to describe flights and explain events instead.
        </p>
        <BenchmarkTable b={b.data} />
      </Panel>
    </div>
  );
}

/* ------------------------------------------------------------ shell */

const TABS: { id: View; label: string }[] = [
  { id: "fleet", label: "Fleet" },
  { id: "flight", label: "Flight" },
  { id: "signatures", label: "Signatures" },
  { id: "benchmark", label: "Benchmark" },
];

export function Dashboard() {
  const { view, setView, flight } = useDashboard();
  return (
    <div className="mx-auto max-w-[1200px] space-y-5 px-6 pb-16 pt-7">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-sky-700">Flight Log Copilot</div>
          <h1 className="mt-1 text-[26px] font-semibold leading-tight tracking-tight text-slate-900">Find and explain what went wrong across a drone fleet</h1>
          <p className="mt-1 max-w-2xl text-[13px] leading-relaxed text-slate-600">
            Real PX4 flight logs, windowed into 46 telemetry channels, with per-flight anomaly detection and NMF telemetry signatures.
            Ask the copilot; it drives this dashboard.
          </p>
        </div>
        <nav className="flex rounded-xl border border-slate-200 bg-white p-1 text-[12px]">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setView(t.id)} className={`rounded-lg px-3 py-1.5 ${view === t.id ? "bg-slate-900 text-white" : "text-slate-600 hover:text-slate-900"}`}>
              {t.label}{t.id === "flight" && flight ? ` · ${flight.short_id}` : ""}
            </button>
          ))}
        </nav>
      </header>
      {view === "fleet" && <FleetView />}
      {view === "flight" && <FlightView />}
      {view === "signatures" && <SignaturesView />}
      {view === "benchmark" && <BenchmarkView />}
      <footer className="pt-2 text-[11px] leading-relaxed text-slate-400">
        Logs: public uploads to PX4 Flight Review (review.px4.io). Positions are shown only in each flight&apos;s local frame; GPS coordinates are never extracted.
      </footer>
    </div>
  );
}

export { useFetch };
