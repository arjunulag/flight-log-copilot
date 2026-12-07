"use client";

import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport, lastAssistantMessageIsCompleteWithToolCalls, type UIMessage } from "ai";
import { useEffect, useMemo, useRef, useState } from "react";
import { ToolCard } from "@/components/ToolCards";
import { useDashboard, useLatest } from "@/components/store";
import type { SignalGroupName } from "@/lib/types";

const SUGGESTIONS = [
  "Give me an overview of the fleet. Where are most of the problems?",
  "What is the most severe event in the fleet, and what probably caused it?",
  "Show me vibration events and find similar ones on other drones.",
  "Which flight's battery sagged the most? Plot the battery for it.",
  "What are the telemetry signatures, and how were they found?",
  "How well does the detector work? Show the benchmark.",
];

type ToolPart = {
  type: string;
  toolCallId: string;
  state: string;
  input?: Record<string, unknown>;
  output?: unknown;
  errorText?: string;
};

export function Chat() {
  const dash = useDashboard();
  const dashRef = useLatest(dash);
  const [input, setInput] = useState("");
  const bottom = useRef<HTMLDivElement>(null);

  // `body` is called when a request is sent, not during render, so every
  // message (including automatic follow-ups after client tools) carries the
  // dashboard state at that moment.
  const transport = useMemo(
    // eslint-disable-next-line react-hooks/refs
    () => new DefaultChatTransport({ api: "/api/chat", body: () => ({ dashboard: dashRef.current.snapshot() }) }),
    [dashRef],
  );

  const { messages, sendMessage, addToolOutput, status, stop, error } = useChat({
    transport,
    sendAutomaticallyWhen: lastAssistantMessageIsCompleteWithToolCalls,
    // Client-side tools: the agent drives the dashboard.
    async onToolCall({ toolCall }) {
      if (toolCall.dynamic) return;
      const d = dashRef.current;
      const input = toolCall.input as Record<string, unknown>;
      const done = (output: unknown) => addToolOutput({ tool: toolCall.toolName, toolCallId: toolCall.toolCallId, output } as never);
      const fail = (errorText: string) =>
        addToolOutput({ tool: toolCall.toolName, toolCallId: toolCall.toolCallId, state: "output-error", errorText } as never);
      try {
        switch (toolCall.toolName) {
          case "open_flight":
            d.openFlight(String(input.flight));
            done({ opened: input.flight });
            break;
          case "focus_event": {
            const f = await d.focusEvent(String(input.event_id));
            done({ focused: input.event_id, flight: f.short_id });
            break;
          }
          case "set_time_window":
            d.setWindow([Number(input.t0), Number(input.t1)]);
            d.setView("flight");
            done({ window: [input.t0, input.t1] });
            break;
          case "show_signals":
            d.setGroups(input.groups as SignalGroupName[]);
            done({ plotted: input.groups });
            break;
          case "show_view":
            d.setView(input.view as "fleet" | "signatures" | "benchmark");
            done({ view: input.view });
            break;
        }
      } catch (e) {
        fail(e instanceof Error ? e.message : String(e));
      }
    },
  });

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const busy = status === "submitted" || status === "streaming";
  const send = (text: string) => {
    if (!text.trim() || busy) return;
    sendMessage({ text });
    setInput("");
  };

  return (
    <aside className="flex h-full flex-col border-l border-slate-200 bg-white">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div>
          <div className="text-[13px] font-semibold text-slate-900">Copilot</div>
          <div className="text-[11px] text-slate-500">answers from the engine · drives the dashboard</div>
        </div>
        {busy && <button onClick={stop} className="rounded-md border border-slate-200 px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-50">Stop</button>}
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
        {messages.length === 0 && (
          <div className="space-y-2">
            <p className="text-[12px] leading-relaxed text-slate-500">
              Ask about the fleet, a flight, or an event. Answers come from the analysis engine and show up as charts.
            </p>
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => send(s)} className="block w-full rounded-xl border border-slate-200 px-3 py-2 text-left text-[12px] text-slate-700 hover:border-sky-300 hover:bg-sky-50/50">
                {s}
              </button>
            ))}
          </div>
        )}
        {messages.map((m) => <Message key={m.id} m={m} />)}
        {status === "submitted" && <Thinking />}
        {error && <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[12px] text-red-800">{error.message}</div>}
        <div ref={bottom} />
      </div>

      <form onSubmit={(e) => { e.preventDefault(); send(input); }} className="border-t border-slate-200 p-3">
        <div className="flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about a flight, an event, the fleet…"
            className="flex-1 rounded-xl border border-slate-300 px-3 py-2 text-[13px] outline-none focus:border-sky-500"
          />
          <button disabled={busy || !input.trim()} className="rounded-xl bg-slate-900 px-3 text-[12px] font-medium text-white disabled:opacity-40">Send</button>
        </div>
      </form>
    </aside>
  );
}

function Thinking() {
  return (
    <div className="flex items-center gap-2 text-[12px] text-slate-500">
      <span className="h-2 w-2 animate-ping rounded-full bg-sky-500" /> thinking…
    </div>
  );
}

function Message({ m }: { m: UIMessage }) {
  if (m.role === "user") {
    const text = m.parts.map((p) => (p.type === "text" ? p.text : "")).join("");
    return <div className="ml-8 rounded-2xl rounded-br-md bg-slate-900 px-3 py-2 text-[13px] text-white">{text}</div>;
  }
  return (
    <div className="space-y-2">
      {m.parts.map((p, i) => {
        if (p.type === "text") return <Markdown key={i} text={p.text} />;
        if (p.type === "reasoning" && p.text.trim())
          return (
            <details key={i} className="text-[12px] text-slate-500">
              <summary className="cursor-pointer select-none">reasoning</summary>
              <div className="mt-1 whitespace-pre-wrap border-l-2 border-slate-200 pl-2">{p.text.trim()}</div>
            </details>
          );
        if (p.type.startsWith("tool-")) return <ToolCard key={i} part={p as unknown as ToolPart} />;
        return null;
      })}
    </div>
  );
}

/** Just enough markdown for chat answers: paragraphs, bullets, **bold**, `code`. */
function Markdown({ text }: { text: string }) {
  const blocks = text.trim().split(/\n{2,}/);
  const inline = (s: string) =>
    s.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((t, i) =>
      t.startsWith("**") ? <strong key={i}>{t.slice(2, -2)}</strong> : t.startsWith("`") ? <code key={i} className="rounded bg-slate-100 px-1 font-mono text-[11px]">{t.slice(1, -1)}</code> : t,
    );
  return (
    <div className="space-y-2 text-[13px] leading-relaxed text-slate-800">
      {blocks.map((b, i) => {
        const lines = b.split("\n");
        if (lines.every((l) => /^\s*([-*]|\d+\.)\s/.test(l)))
          return <ul key={i} className="list-disc space-y-0.5 pl-5">{lines.map((l, j) => <li key={j}>{inline(l.replace(/^\s*([-*]|\d+\.)\s/, ""))}</li>)}</ul>;
        if (/^#{1,4}\s/.test(b)) return <div key={i} className="font-semibold">{inline(b.replace(/^#+\s/, ""))}</div>;
        return <p key={i}>{lines.map((l, j) => <span key={j}>{inline(l)}{j < lines.length - 1 && <br />}</span>)}</p>;
      })}
    </div>
  );
}
