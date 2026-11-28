import { NextRequest } from "next/server";

export const maxDuration = 300;

const allowedRoutes = new Set(["health", "preview", "run", "batch-predict", "predict"]);
type RouteContext = { params: Promise<{ path: string[] }> };

async function proxy(request: NextRequest, context: RouteContext) {
  const { path } = await context.params;
  if (path.length !== 1 || !allowedRoutes.has(path[0])) {
    return Response.json({ detail: "Not found." }, { status: 404 });
  }

  const configuredBase = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
  const base = configuredBase.endsWith("/") ? configuredBase : `${configuredBase}/`;
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  headers.set("accept", "application/json");

  const upstream = await fetch(new URL(path[0], base), {
    method: request.method,
    headers,
    body: request.method === "GET" || request.method === "HEAD"
      ? undefined
      : await request.arrayBuffer(),
    cache: "no-store",
  });

  const responseHeaders = new Headers();
  const upstreamType = upstream.headers.get("content-type");
  if (upstreamType) responseHeaders.set("content-type", upstreamType);
  const disposition = upstream.headers.get("content-disposition");
  if (disposition) responseHeaders.set("content-disposition", disposition);
  return new Response(upstream.body, {
    status: upstream.status,
    headers: responseHeaders,
  });
}

export const GET = proxy;
export const POST = proxy;
