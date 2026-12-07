// Server-side client for the Python flight-log engine (engine/server.py).
export const ENGINE_URL = process.env.FLIGHT_ENGINE_URL ?? "http://127.0.0.1:8002";

export async function engine<T = unknown>(path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${ENGINE_URL}${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new Error("The flight-log engine is not running. Start it with: npm run engine");
  }
  const text = await res.text();
  if (!res.ok) {
    let detail = text;
    try {
      detail = JSON.parse(text).detail ?? text;
    } catch {}
    throw new Error(String(detail));
  }
  return JSON.parse(text) as T;
}
