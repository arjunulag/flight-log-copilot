import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAI } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import {
  convertToModelMessages,
  createUIMessageStreamResponse,
  isStepCount,
  streamText,
  tool,
  toUIMessageStream,
  type UIMessage,
} from "ai";
import { z } from "zod";
import { engine } from "@/lib/engine";
import type { Benchmark, Explanation, FlightDetail, FlightEvent, FlightSummary, Fleet, Signals, Signatures } from "@/lib/types";
import { SIGNAL_GROUPS } from "@/lib/types";

export const maxDuration = 300;

const SUBSYSTEMS = ["vibration", "attitude", "position", "motion", "propulsion", "power", "navigation"] as const;
const subsystem = z.enum(SUBSYSTEMS);
const flightId = z.string().describe("Flight id or its first 8 characters, e.g. '296e8205'");
const eventId = z.string().describe("Event id, e.g. '296e8205-2' (flight prefix, dash, number)");
const r2 = (v: number | null | undefined) => (v == null ? null : Math.round(v * 100) / 100);

// The model only reads compact summaries. The chat cards fetch the full data
// (curves, trajectories) from the engine themselves, which keeps prompts small
// enough for a local model.
const briefEvent = (e: FlightEvent) => ({
  id: e.id,
  subsystem: e.subsystem,
  score: r2(e.peak_score),
  t: `${Math.round(e.t0)}-${Math.round(e.t1)}s`,
  mode: e.mode,
  channels: e.top_channels.slice(0, 3).map((c) => c.channel),
  ...(e.hardware ? { hardware: e.hardware } : {}),
  ...(e.similarity != null ? { similarity: r2(e.similarity) } : {}),
});
const briefFlight = (f: FlightSummary) => ({
  id: f.short_id,
  hardware: f.hardware,
  airborne_s: f.airborne_s,
  modes: f.modes.join(", "),
  events: f.n_events,
  peak_score: f.peak_score,
  px4_warnings: f.n_px4_warnings,
});

const serverTools = {
  get_fleet_summary: tool({
    description:
      "Overview of the fleet: number of flights and airborne hours, flight controllers, firmware, detected events by subsystem, and the telemetry signatures.",
    inputSchema: z.object({}),
    execute: async () => {
      const f = await engine<Fleet>("/fleet");
      return {
        flights: f.n_flights,
        airborne_hours: f.airborne_hours,
        flight_controllers: Object.keys(f.hardware).length,
        top_hardware: Object.entries(f.hardware).slice(0, 5).map(([k, v]) => `${k} ×${v}`),
        events: f.n_events,
        flights_with_events: f.flights_with_events,
        events_by_subsystem: f.events_by_subsystem,
        signatures: f.signatures.map((s) => `${s.id}: ${s.name}`),
      };
    },
  }),

  list_flights: tool({
    description:
      "List flights, optionally filtered by flight-controller hardware or by the subsystem of their events, sorted by peak anomaly score, number of events, airborne time, PX4 warnings, or a signature id (SA, SB, ...) relative to the fleet.",
    inputSchema: z.object({
      hardware: z.string().optional().describe("Substring of the flight controller name, e.g. 'FMU_V6X'"),
      subsystem: subsystem.optional(),
      sort_by: z.string().optional().describe("peak_score (default), n_events, airborne_s, n_px4_warnings, or a signature id like SB"),
      limit: z.number().int().min(1).max(30).optional(),
    }),
    execute: async (args) => {
      const r = await engine<{ total_matching: number; sorted_by: string; flights: FlightSummary[] }>("/flights", {
        ...args,
        limit: args.limit ?? 10,
      });
      return { total_matching: r.total_matching, sorted_by: r.sorted_by, flights: r.flights.slice(0, 6).map(briefFlight) };
    },
  }),

  get_flight: tool({
    description:
      "Details of one flight: hardware, firmware, flight modes, detected events, PX4's own warnings, and how its signature mix compares with the fleet.",
    inputSchema: z.object({ flight: flightId }),
    execute: async ({ flight }) => {
      const f = await engine<FlightDetail>(`/flight/${encodeURIComponent(flight)}`);
      const unusual = Object.entries(f.signature_vs_fleet)
        .filter(([, v]) => v != null && (v > 2 || v < 0.3))
        .map(([k, v]) => `${k} ×${v}`);
      return {
        ...briefFlight(f),
        firmware: f.firmware,
        events: f.events.map(briefEvent),
        px4_warnings: f.px4_messages.slice(0, 6).map((m) => `${Math.round(m.t)}s ${m.text}`),
        signature_vs_fleet_unusual: unusual,
      };
    },
  }),

  search_events: tool({
    description: "Search detected events across the whole fleet, by subsystem, minimum score, or hardware. Sorted by score, highest first.",
    inputSchema: z.object({
      subsystem: subsystem.optional(),
      min_score: z.number().optional(),
      hardware: z.string().optional(),
      limit: z.number().int().min(1).max(30).optional(),
    }),
    execute: async (args) => {
      const r = await engine<{ total_matching: number; events: FlightEvent[] }>("/events", { ...args, limit: args.limit ?? 10 });
      return { total_matching: r.total_matching, events: r.events.slice(0, 6).map(briefEvent) };
    },
  }),

  explain_event: tool({
    description:
      "Explain one event: which channels moved and by how much (vs. the same flight and vs. the fleet), which telemetry signature changed, and what PX4 itself logged nearby.",
    inputSchema: z.object({ event_id: eventId }),
    execute: async ({ event_id }) => {
      const x = await engine<Explanation>(`/explain/${encodeURIComponent(event_id)}`);
      return {
        event: briefEvent(x.event),
        hardware: x.hardware,
        channels: x.channels.map(
          (c) => `${c.channel}: ${c.during_event} ${c.unit} during vs ${c.flight_typical} typical for this flight (fleet ${c.fleet_typical}), z=${c.z}`,
        ),
        signature_change: x.signature_change.slice(0, 2).map((s) => `${s.signature} ${s.name}: ×${s.ratio}`),
        px4_messages_nearby: x.px4_messages_nearby.slice(0, 5).map((m) => `${Math.round(m.t)}s ${m.level} ${m.text}`),
      };
    },
  }),

  find_similar_events: tool({
    description:
      "Find events on other flights whose anomaly pattern (which channels went abnormal, and how much) is most similar to a given event.",
    inputSchema: z.object({ event_id: eventId, limit: z.number().int().min(1).max(15).optional() }),
    execute: async ({ event_id, limit }) => {
      const r = await engine<{ query: FlightEvent; matches: FlightEvent[] }>("/similar", { event_id, limit: limit ?? 6 });
      return { query: briefEvent(r.query), matches: r.matches.slice(0, 5).map(briefEvent) };
    },
  }),

  get_signal_stats: tool({
    description: `Min / mean / max of raw signals in a flight, optionally in a time range. Groups: ${SIGNAL_GROUPS.join(", ")}. The chat shows them as a plot.`,
    inputSchema: z.object({
      flight: flightId,
      groups: z.array(z.enum(SIGNAL_GROUPS)).min(1).max(4),
      t0: z.number().optional(),
      t1: z.number().optional(),
    }),
    execute: async ({ flight, groups, t0, t1 }) => {
      const s = await engine<Signals>("/signals", { flight, groups, t0, t1, max_points: 400 });
      const out: Record<string, unknown> = {};
      for (const [g, d] of Object.entries(s.groups)) {
        if (d.error) {
          out[g] = d.error;
          continue;
        }
        out[g] = Object.fromEntries(
          Object.entries(d.series).map(([k, v]) => {
            const x = v.filter((n): n is number => n != null);
            if (!x.length) return [k, "no data"];
            const mean = x.reduce((a, b) => a + b, 0) / x.length;
            return [k, { min: r2(Math.min(...x)), mean: r2(mean), max: r2(Math.max(...x)), unit: d.unit }];
          }),
        );
      }
      return out;
    },
  }),

  describe_signatures: tool({
    description: "Describe the telemetry signatures (NMF patterns learned from the fleet): their dominant subsystems and top channels.",
    inputSchema: z.object({}),
    execute: async () => {
      const s = await engine<Signatures>("/signatures");
      return {
        k: s.k,
        signatures: s.signatures.map((g) => ({
          id: g.id,
          name: g.name,
          top_channels: g.top_channels.slice(0, 4).map((c) => c.channel),
          highest_flights: g.highest_flights,
        })),
      };
    },
  }),

  get_benchmark: tool({
    description:
      "Results of the fault-injection benchmark: how well each detector finds and diagnoses five injected fault types on held-out real flights.",
    inputSchema: z.object({}),
    execute: async () => {
      const b = await engine<Benchmark>("/benchmark");
      return {
        setup: `${b.n_flights} real flights, ${b.folds}-fold leave-flights-out, one injection per fault type per test flight`,
        summary: Object.fromEntries(
          Object.entries(b.summary).map(([m, s]) => [
            m,
            { mean_auc: r2(s.mean_auc), detection: r2(s.mean_detection_rate), diagnosis: r2(s.mean_diagnosis_accuracy), alarms_per_hour: s.alarms_per_clean_hour },
          ]),
        ),
        auc_by_fault: Object.fromEntries(
          Object.entries(b.faults).map(([f, v]) => [f, Object.fromEntries(Object.entries(v).map(([m, x]) => [m, r2(x.auc)]))]),
        ),
      };
    },
  }),
};

// Client-side tools: no execute here. The browser runs them
// (components/Chat.tsx) and they move the dashboard.
const clientTools = {
  open_flight: tool({
    description: "Open a flight in the main dashboard (trajectory, anomaly timeline, signals).",
    inputSchema: z.object({ flight: flightId }),
  }),
  focus_event: tool({
    description: "Open an event's flight in the dashboard, zoom the plots to the event and highlight it.",
    inputSchema: z.object({ event_id: eventId }),
  }),
  set_time_window: tool({
    description: "Zoom the dashboard's signal plots to a time range of the open flight (seconds from log start).",
    inputSchema: z.object({ t0: z.number(), t1: z.number() }),
  }),
  show_signals: tool({
    description: `Choose which signal groups the dashboard plots. Groups: ${SIGNAL_GROUPS.join(", ")}.`,
    inputSchema: z.object({ groups: z.array(z.enum(SIGNAL_GROUPS)).min(1).max(4) }),
  }),
  show_view: tool({
    description: "Switch the dashboard to the fleet overview, the signature model, or the benchmark.",
    inputSchema: z.object({ view: z.enum(["fleet", "signatures", "benchmark"]) }),
  }),
};

const instructions = `You are Flight Log Copilot, an analysis assistant for a fleet of real PX4 quadrotor flight logs (public logs from PX4 Flight Review, many different drones and flight controllers).

How the analysis works:
- Each flight is cut into 2 s windows while airborne. Each window has 46 non-negative channels in 7 subsystems: vibration (IMU band power 2-45 Hz), attitude (attitude / rate tracking error), position (position / velocity tracking error), motion (speed, tilt, yaw rate), propulsion (motor commands: thrust, imbalance, saturation), power (battery current and voltage sag) and navigation (GNSS accuracy, satellites, GNSS data dropouts, EKF test ratios).
- Events come from a calibrated per-channel detector: each channel is compared with the same flight's own typical level; a score of 1.0 is as unusual as the top 0.5% of normal flight; events are runs above the fleet threshold (about 1% of windows).
- Telemetry signatures (SA, SB, ...) are NMF patterns learned from the whole fleet, the same method as mutational signatures in cancer genomics. They describe operating regimes and fleet differences. They explain events and compare flights; they do not raise alarms (the benchmark showed the per-channel detector is the better alarm).
- PX4's own logged warnings are shown next to events. They are independent evidence.

How to work:
- Answer from tool results, never from memory. Call tools whenever you need numbers.
- The chat renders tool results as charts and cards, so do not repeat every number. Give the finding in a few sentences and interpret it physically, the way a robotics engineer would.
- When you discuss a specific flight or event, also call open_flight or focus_event so the dashboard follows along.
- Be careful with claims: an anomaly is "unusual for this flight", not proof of a fault. Say when evidence is weak, and when a flight without GNSS (indoor / vision navigation) explains missing data.
- Use the current dashboard state below to resolve "this flight", "this event" and "here".`;

function pickModel() {
  const spec =
    process.env.COPILOT_MODEL ??
    (process.env.OPENAI_API_KEY
      ? "openai/gpt-5.4-mini"
      : process.env.ANTHROPIC_API_KEY
        ? "anthropic/claude-sonnet-5-5"
        : "ollama/qwen3-flight");
  if (spec.startsWith("ollama/")) {
    const ollama = createOpenAICompatible({ name: "ollama", baseURL: process.env.OLLAMA_BASE_URL ?? "http://127.0.0.1:11434/v1" });
    return { model: ollama.chatModel(spec.slice("ollama/".length)), local: true };
  }
  if (spec.startsWith("openai/")) {
    return { model: createOpenAI()(spec.slice("openai/".length)), local: false };
  }
  if (spec.startsWith("anthropic/")) {
    return { model: createAnthropic()(spec.slice("anthropic/".length)), local: false };
  }
  throw new Error(`COPILOT_MODEL must start with openai/, anthropic/ or ollama/, got ${spec}`);
}

// "/no_think" switches off the reasoning trace of hybrid Qwen3 models. Thinking-only
// models (e.g. the current qwen3:4b) ignore it; their reasoning arrives as separate
// reasoning parts, which the chat shows collapsed.
const localNote = `

Tool use: call one tool at a time and wait for its result. The chat already shows the numbers as a card, so answer in 2-4 short sentences. Do not show your reasoning.
/no_think`;

export async function POST(req: Request) {
  // A hosted deployment cannot reach a local Ollama server, so without a key there is no model.
  if (process.env.VERCEL && !process.env.OPENAI_API_KEY && !process.env.ANTHROPIC_API_KEY && !process.env.COPILOT_MODEL) {
    return new Response(
      "Chat is not enabled on this deployment (it needs a model API key). The dashboard works fully; " +
        "to try the copilot, run the project locally with a free local model (see the README).",
      { status: 503, headers: { "content-type": "text/plain" } },
    );
  }
  const { messages, dashboard }: { messages: UIMessage[]; dashboard?: unknown } = await req.json();
  const { model, local } = pickModel();
  const result = streamText({
    model,
    instructions: `${instructions}${local ? localNote : ""}\n\nCurrent dashboard state: ${JSON.stringify(dashboard ?? {})}`,
    messages: await convertToModelMessages(messages),
    tools: { ...serverTools, ...clientTools },
    stopWhen: isStepCount(8),
    // Qwen3 "thinks" by default, which multiplies latency on a CPU.
  });
  return createUIMessageStreamResponse({
    stream: toUIMessageStream({
      stream: result.stream,
      onError: (e) => (e instanceof Error ? e.message : String(e)),
    }),
  });
}
