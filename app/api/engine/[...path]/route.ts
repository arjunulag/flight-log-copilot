// Same-origin proxy so the dashboard can read the Python engine without CORS.
import { ENGINE_URL } from "@/lib/engine";

const ALLOWED = new Set(["fleet", "flights", "flight", "signals", "events", "explain", "similar", "signatures", "benchmark"]);

async function proxy(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  if (!ALLOWED.has(path[0])) return new Response("Not found", { status: 404 });
  const url = new URL(req.url);
  const target = `${ENGINE_URL}/${path.map(encodeURIComponent).join("/")}${url.search}`;
  try {
    const res = await fetch(target, {
      method: req.method,
      headers: { "content-type": "application/json" },
      body: req.method === "POST" ? await req.text() : undefined,
      cache: "no-store",
    });
    return new Response(await res.text(), { status: res.status, headers: { "content-type": "application/json" } });
  } catch {
    return Response.json({ detail: "The flight-log engine is not running. Start it with: npm run engine" }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
