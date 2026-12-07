// Shapes returned by the Python engine (engine/engine.py).

export type Subsystem = "vibration" | "attitude" | "position" | "motion" | "propulsion" | "power" | "navigation";

export type FlightEvent = {
  id: string;
  flight: string;
  t0: number;
  t1: number;
  t_peak: number;
  peak_score: number;
  subsystem: Subsystem;
  subsystems: Record<string, number>;
  top_channels: { channel: string; z: number }[];
  mode: string;
  hardware?: string;
  similarity?: number;
};

export type FlightSummary = {
  id: string;
  short_id: string;
  hardware: string;
  firmware: string;
  airframe: string;
  airborne_s: number;
  modes: string[];
  n_events: number;
  peak_score: number;
  event_subsystems: Record<string, number>;
  n_px4_warnings: number;
  signature_vs_fleet: Record<string, number | null>;
};

export type FlightDetail = FlightSummary & {
  airborne: [number, number][];
  duration_s: number;
  events: FlightEvent[];
  px4_messages: { t: number; level: string; text: string }[];
  mode_changes: { t: number; mode: string }[];
  trajectory: { t: number[]; x: number[]; y: number[]; alt: number[] };
  timeline: { t: number[]; score: number[]; exposures: Record<string, number[]> };
  threshold: number;
};

export type Fleet = {
  n_flights: number;
  airborne_hours: number;
  n_windows: number;
  hardware: Record<string, number>;
  firmware: Record<string, number>;
  n_events: number;
  events_by_subsystem: Record<string, number>;
  flights_with_events: number;
  signatures: { id: string; name: string }[];
  detector: { threshold: number; target_alarm_rate: number };
  benchmark_summary: Record<string, BenchmarkSummary> | null;
};

export type SignalGroup = {
  t: number[];
  series: Record<string, (number | null)[]>;
  unit: string;
  error?: string;
};

export type Signals = { flight: string; groups: Record<string, SignalGroup> };

export type Explanation = {
  event: FlightEvent;
  hardware: string;
  channels: {
    channel: string;
    subsystem: string;
    unit: string;
    z: number;
    during_event: number;
    flight_typical: number;
    fleet_typical: number;
  }[];
  signature_change: { signature: string; name: string; during_event: number; flight_typical: number; ratio: number }[];
  px4_messages_nearby: { t: number; level: string; text: string }[];
};

export type Signature = {
  id: string;
  index: number;
  name: string;
  subsystem_share: Record<string, number>;
  weights: Record<string, number>;
  top_channels: { channel: string; weight: number }[];
  fleet_median_exposure: number;
  highest_flights: string[];
};

export type Signatures = {
  k: number;
  k_selection: { k: number; stability: number; rel_error: number }[];
  signatures: Signature[];
  subsystems: Subsystem[];
  channels: { name: string; subsystem: string; unit: string }[];
};

export type BenchmarkRow = {
  auc: number;
  avg_precision: number;
  prevalence: number;
  detection_rate: number;
  diagnosis_accuracy: number;
  n_injections: number;
};

export type BenchmarkSummary = {
  mean_auc: number;
  mean_detection_rate: number;
  mean_diagnosis_accuracy: number;
  alarms_per_clean_hour: number;
};

export type Benchmark = {
  n_flights: number;
  k: number;
  folds: number;
  clean_flight_hours: number;
  target_alarm_rate: number;
  faults: Record<string, Record<string, BenchmarkRow>>;
  summary: Record<string, BenchmarkSummary>;
};

export const SIGNAL_GROUPS = ["vibration", "attitude", "rates", "altitude", "position", "motors", "battery", "gnss", "ekf"] as const;
export type SignalGroupName = (typeof SIGNAL_GROUPS)[number];
