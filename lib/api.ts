// Browser-side client: goes through the same-origin proxy at /api/engine.
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`/api/engine/${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const json = await res.json();
  if (!res.ok) throw new Error(json.detail ?? `Request failed (${res.status})`);
  return json as T;
}
