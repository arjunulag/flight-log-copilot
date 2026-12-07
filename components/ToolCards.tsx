"use client";

import { BenchmarkTable, FlightTable, Skeleton, fmtDur, useFetch } from "@/components/Dashboard";
import { ScoreTimeline, SignalPlot, SubsystemDot, SUBSYSTEM_COLOR, Trajectory, WeightBars } from "@/components/charts";
import { GROUPS_FOR, useDashboard } from "@/components/store";
import type { Benchmark, Explanation, FlightDetail, FlightEvent, FlightSummary, Fleet, Signals, Signatures, Subsystem } from "@/lib/types";

type ToolPart = {
  type: string;
  toolCallId: string;
  state: string;
  input?: Record<string, unknown>;
  output?: unknown;
  errorText?: string;
};

function Card({ title, sub, children }: { title: string; sub?: string; children?: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <div className="text-[12px] font-semibold text-slate-900">{title}</div>
        {sub && <div className="truncate text-[10px] text-slate-500">{sub}</div>}
      </div>
      {children}
    </div>
  );
}

function Running({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-2 rounded-xl border border-dashed border-slate-300 px-3 py-2 text-[12px] text-slate-500">
      <span className="h-2 w-2 animate-ping rounded-full bg-sky-500" />
      {label}
    </div>
  );
}

function Chip({ children }: { children: React.ReactNode }) {
  return (
    <div className="inline-flex items-center gap-1.5 rounded-full bg-slate-900 px-2.5 py-1 text-[11px] text-white">
      <span className="text-sky-300">↳</span> {children}
    </div>
  );
}

/** Fetch the full data a card draws (tool results sent to the model are summaries). */
function Fetched<T>({ path, body, label, children }: { path: string; body?: unknown; label: string; children: (d: T) => React.ReactNode }) {
  const r = useFetch<T>(path, body);
  if (!r) return <Running label={label} />;
  if (r.error) return <Card title="Engine error">{<div className="text-[12px] text-red-700">{r.error}</div>}</Card>;
  return <>{children(r.data as T)}</>;
}

function EventList({ events, showSimilarity }: { events: FlightEvent[]; showSimilarity?: boolean }) {
  const { focusEvent } = useDashboard();
  return (
    <div className="space-y-1">
      {events.map((e) => (
        <button key={e.id} onClick={() => focusEvent(e.id)} className="flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-[11px] hover:bg-white">
          <SubsystemDot s={e.subsystem} />
          <span className="font-mono text-sky-700">{e.id}</span>
          <span className="truncate text-slate-600">{e.top_channels[0]?.channel}</span>
          <span className="ml-auto shrink-0 tabular-nums text-slate-500">
            {showSimilarity && e.similarity != null ? `sim ${e.similarity.toFixed(2)} · ` : ""}
            {e.peak_score.toFixed(1)}
          </span>
        </button>
      ))}
    </div>
  );
}

const CLIENT_LABEL: Record<string, (i: Record<string, unknown>) => string> = {
  open_flight: (i) => `Opened flight ${i.flight}`,
  focus_event: (i) => `Focused event ${i.event_id}`,
  set_time_window: (i) => `Zoomed to ${Math.round(Number(i.t0))}–${Math.round(Number(i.t1))} s`,
  show_signals: (i) => `Plotting ${(i.groups as string[]).join(", ")}`,
  show_view: (i) => `Showing ${i.view}`,
};

export function ToolCard({ part }: { part: ToolPart }) {
  const name = part.type.slice("tool-".length);
  const input = part.input ?? {};
  const done = part.state === "output-available";

  if (part.state === "output-error") {
    return <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-800">{name}: {part.errorText}</div>;
  }
  if (CLIENT_LABEL[name]) return done ? <Chip>{CLIENT_LABEL[name](input)}</Chip> : null;

  switch (name) {
    case "get_fleet_summary":
      if (!done) return <Running label="Reading the fleet…" />;
      return (
        <Fetched<Fleet> path="fleet" label="Reading the fleet…">
          {(f) => {
            const max = Math.max(1, ...Object.values(f.events_by_subsystem));
            return (
              <Card title="Fleet" sub={`${f.n_flights} flights · ${f.airborne_hours.toFixed(1)} h · ${Object.keys(f.hardware).length} flight controllers`}>
                <div className="space-y-1">
                  {Object.entries(f.events_by_subsystem).map(([s, n]) => (
                    <div key={s} className="grid grid-cols-[80px_1fr_20px] items-center gap-2 text-[11px]">
                      <span className="flex items-center gap-1"><SubsystemDot s={s} />{s}</span>
                      <div className="h-1.5 rounded-full bg-slate-200"><div className="h-full rounded-full" style={{ width: `${(n / max) * 100}%`, background: SUBSYSTEM_COLOR[s] }} /></div>
                      <span className="text-right tabular-nums text-slate-500">{n}</span>
                    </div>
                  ))}
                </div>
              </Card>
            );
          }}
        </Fetched>
      );

    case "list_flights":
      if (!done) return <Running label="Listing flights…" />;
      return <FlightListCard input={input} />;

    case "get_flight":
      if (!done) return <Running label={`Reading flight ${input.flight ?? ""}…`} />;
      return (
        <Fetched<FlightDetail> path={`flight/${encodeURIComponent(String(input.flight))}`} label="Reading flight…">
          {(f) => (
            <Card title={`Flight ${f.short_id}`} sub={`${f.hardware} · ${fmtDur(f.airborne_s)} · ${f.n_events} events`}>
              <div className="grid grid-cols-[110px_1fr] items-center gap-2">
                <Trajectory flight={f} size={180} />
                <ScoreTimeline flight={f} height={100} />
              </div>
            </Card>
          )}
        </Fetched>
      );

    case "search_events":
      if (!done) return <Running label="Searching events…" />;
      return (
        <Fetched<{ total_matching: number; events: FlightEvent[] }> path="events" body={{ ...input, limit: Number(input.limit ?? 10) }} label="Searching events…">
          {(r) => (
            <Card title={`${r.events.length} of ${r.total_matching} events`} sub={input.subsystem ? String(input.subsystem) : "all subsystems"}>
              <EventList events={r.events} />
            </Card>
          )}
        </Fetched>
      );

    case "explain_event":
      if (!done) return <Running label={`Explaining ${input.event_id ?? "event"}…`} />;
      return <ExplainCard eventId={String(input.event_id)} />;

    case "find_similar_events":
      if (!done) return <Running label="Searching the fleet for similar events…" />;
      return (
        <Fetched<{ query: FlightEvent; matches: FlightEvent[] }> path="similar" body={{ event_id: input.event_id, limit: Number(input.limit ?? 6) }} label="Searching…">
          {(r) => (
            <Card title={`Like ${r.query.id}`} sub="cosine similarity of channel-anomaly profiles">
              <EventList events={r.matches} showSimilarity />
            </Card>
          )}
        </Fetched>
      );

    case "get_signal_stats":
      if (!done) return <Running label="Reading signals…" />;
      return (
        <Fetched<Signals> path="signals" body={{ flight: input.flight, groups: input.groups, t0: input.t0, t1: input.t1, max_points: 400 }} label="Reading signals…">
          {(s) => (
            <Card title={`Signals · ${String(input.flight).slice(0, 8)}`} sub={input.t0 != null ? `${input.t0}–${input.t1} s` : "whole log"}>
              <div className="space-y-3">
                {Object.entries(s.groups).map(([g, d]) => <SignalPlot key={g} name={g} group={d} height={110} compact />)}
              </div>
            </Card>
          )}
        </Fetched>
      );

    case "describe_signatures":
      if (!done) return <Running label="Reading the signature model…" />;
      return (
        <Fetched<Signatures> path="signatures" label="Reading signatures…">
          {(d) => (
            <Card title={`${d.k} telemetry signatures`} sub="NMF on 46 channels · top weights">
              <div className="space-y-3">
                {d.signatures.map((g) => (
                  <div key={g.id}>
                    <div className="mb-1 text-[11px] font-semibold text-slate-700">{g.id} · {g.name}</div>
                    <WeightBars weights={g.weights} channels={d.channels} max={4} />
                  </div>
                ))}
              </div>
            </Card>
          )}
        </Fetched>
      );

    case "get_benchmark":
      if (!done) return <Running label="Reading the benchmark…" />;
      return (
        <Fetched<Benchmark> path="benchmark" label="Reading the benchmark…">
          {(b) => (
            <Card title="Fault-injection benchmark" sub={`${b.n_flights} flights · leave-flights-out`}>
              <BenchmarkTable b={b} compact />
            </Card>
          )}
        </Fetched>
      );
  }
  return null;
}

function FlightListCard({ input }: { input: Record<string, unknown> }) {
  const { openFlight } = useDashboard();
  return (
    <Fetched<{ total_matching: number; sorted_by: string; flights: FlightSummary[] }> path="flights" body={{ ...input, limit: Number(input.limit ?? 10) }} label="Listing flights…">
      {(r) => (
        <Card title={`${r.flights.length} of ${r.total_matching} flights`} sub={`sorted by ${r.sorted_by}`}>
          <FlightTable flights={r.flights} onOpen={openFlight} compact />
        </Card>
      )}
    </Fetched>
  );
}

function ExplainCard({ eventId }: { eventId: string }) {
  return (
    <Fetched<Explanation> path={`explain/${encodeURIComponent(eventId)}`} label="Explaining…">
      {(x) => {
        const e = x.event;
        const groups = GROUPS_FOR[e.subsystem as Subsystem] ?? ["vibration"];
        const pad = Math.max(15, (e.t1 - e.t0) * 1.5);
        return (
          <Card title={`${e.id} · ${e.subsystem}`} sub={`${x.hardware} · ${Math.round(e.t0)}–${Math.round(e.t1)} s · ${e.mode}`}>
            <div className="space-y-1">
              {x.channels.map((c) => (
                <div key={c.channel} className="grid grid-cols-[1fr_auto] gap-2 text-[11px]">
                  <span className="flex items-center gap-1.5 font-mono text-slate-700"><SubsystemDot s={c.subsystem} />{c.channel}</span>
                  <span className="tabular-nums text-slate-500">
                    <strong className="text-slate-900">{c.during_event}</strong> vs {c.flight_typical} {c.unit} · z {c.z}
                  </span>
                </div>
              ))}
            </div>
            <EventSignals flight={e.flight} groups={groups} t0={Math.max(0, e.t0 - pad)} t1={e.t1 + pad} band={[e.t0, e.t1]} sub={e.subsystem} />
            {x.signature_change.length > 0 && (
              <div className="mt-2 text-[11px] text-slate-600">
                Signature shift: {x.signature_change.slice(0, 2).map((s) => `${s.signature} ${s.name} ×${s.ratio}`).join(" · ")}
              </div>
            )}
            {x.px4_messages_nearby.length > 0 && (
              <div className="mt-2 space-y-0.5 rounded-lg bg-white p-2 font-mono text-[10px]">
                <div className="mb-1 font-sans text-[10px] font-semibold uppercase tracking-wider text-slate-500">PX4 logged nearby</div>
                {x.px4_messages_nearby.slice(0, 5).map((m, i) => (
                  <div key={i} className="truncate" title={m.text}>
                    <span className="text-slate-400">{m.t.toFixed(0)}s </span>
                    <span className={m.level === "WARNING" ? "text-amber-700" : "text-red-700"}>{m.text}</span>
                  </div>
                ))}
              </div>
            )}
          </Card>
        );
      }}
    </Fetched>
  );
}

function EventSignals({ flight, groups, t0, t1, band, sub }: { flight: string; groups: string[]; t0: number; t1: number; band: [number, number]; sub: string }) {
  const r = useFetch<Signals>("signals", { flight, groups: groups.slice(0, 1), t0, t1, max_points: 300 });
  if (!r?.data) return <div className="mt-2"><Skeleton h={100} /></div>;
  const fakeEvent = { id: "band", t0: band[0], t1: band[1], subsystem: sub } as FlightEvent;
  return (
    <div className="mt-2">
      {Object.entries(r.data.groups).map(([g, d]) => <SignalPlot key={g} name={g} group={d} height={100} events={[fakeEvent]} highlight="band" compact />)}
    </div>
  );
}
