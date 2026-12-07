"use client";

import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { FlightDetail, Fleet, SignalGroupName, Subsystem } from "@/lib/types";

export type View = "fleet" | "flight" | "signatures" | "benchmark";

type DashboardState = {
  view: View;
  setView: (v: View) => void;
  fleet: Fleet | null;
  flightId: string | null;
  openFlight: (id: string) => void;
  flight: FlightDetail | null;
  flightError: string | null;
  window: [number, number] | null;
  setWindow: (w: [number, number] | null) => void;
  groups: SignalGroupName[];
  setGroups: (g: SignalGroupName[]) => void;
  eventId: string | null;
  focusEvent: (eventId: string) => Promise<FlightDetail>;
  /** Snapshot sent to the agent with every message. */
  snapshot: () => Record<string, unknown>;
};

const Ctx = createContext<DashboardState | null>(null);

export function useDashboard() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useDashboard outside DashboardProvider");
  return v;
}

/** Which signal groups best show an event in each subsystem. */
export const GROUPS_FOR: Record<Subsystem, SignalGroupName[]> = {
  vibration: ["vibration", "rates"],
  attitude: ["attitude", "rates"],
  position: ["altitude", "position"],
  motion: ["rates", "altitude"],
  propulsion: ["motors", "attitude"],
  power: ["battery", "motors"],
  navigation: ["gnss", "ekf"],
};

export function DashboardProvider({ children }: { children: React.ReactNode }) {
  const [view, setView] = useState<View>("fleet");
  const [fleet, setFleet] = useState<Fleet | null>(null);
  const [flightId, setFlightId] = useState<string | null>(null);
  const [flightResult, setFlightResult] = useState<{ id: string; data?: FlightDetail; error?: string } | null>(null);
  const [window, setWindow] = useState<[number, number] | null>(null);
  const [groups, setGroups] = useState<SignalGroupName[]>(["vibration", "attitude", "motors"]);
  const [eventId, setEventId] = useState<string | null>(null);

  useEffect(() => {
    api<Fleet>("fleet").then(setFleet).catch(() => {});
  }, []);

  useEffect(() => {
    if (!flightId || flightResult?.id === flightId) return;
    let live = true;
    api<FlightDetail>(`flight/${flightId}`)
      .then((data) => live && setFlightResult({ id: flightId, data }))
      .catch((e) => live && setFlightResult({ id: flightId, error: String(e.message ?? e) }));
    return () => {
      live = false;
    };
  }, [flightId, flightResult?.id]);

  // A result for another flight reads as "loading".
  const current = flightResult && flightResult.id === flightId ? flightResult : null;
  const flight = current?.data ?? null;
  const flightError = current?.error ?? null;

  const value = useMemo<DashboardState>(() => {
    const openFlight = (id: string) => {
      setFlightId(id);
      setWindow(null);
      setEventId(null);
      setView("flight");
    };
    return {
      view,
      setView,
      fleet,
      flightId,
      openFlight,
      flight,
      flightError,
      window,
      setWindow,
      groups,
      setGroups,
      eventId,
      focusEvent: async (id: string) => {
        const prefix = id.split("-")[0];
        const f = await api<FlightDetail>(`flight/${encodeURIComponent(prefix)}`);
        const ev = f.events.find((e) => e.id === id);
        if (!ev) throw new Error(`No event ${id}`);
        setFlightResult({ id: f.id, data: f });
        setFlightId(f.id);
        setView("flight");
        setEventId(id);
        const pad = Math.max(15, (ev.t1 - ev.t0) * 1.5);
        setWindow([Math.max(0, ev.t0 - pad), ev.t1 + pad]);
        setGroups(GROUPS_FOR[ev.subsystem] ?? ["vibration"]);
        return f;
      },
      snapshot: () => ({
        view,
        open_flight: flight ? { id: flight.short_id, hardware: flight.hardware, events: flight.events.map((e) => e.id) } : null,
        highlighted_event: eventId,
        time_window_s: window,
        plotted_signals: groups,
      }),
    };
  }, [view, fleet, flightId, flight, flightError, window, groups, eventId]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

/** Latest value in a ref, for callbacks created once (e.g. the chat transport). */
export function useLatest<T>(v: T) {
  const r = useRef(v);
  useEffect(() => {
    r.current = v;
  });
  return r;
}
