const BACKEND_HOST = "life-os-backend.mahdikhoshghadam85.workers.dev";
const FRONTEND_HOST = "life-os-app-8nw.pages.dev";
const PORT = Number(Deno.env.get("PORT") || "10000");

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

function safeClose(ws: WebSocket, code?: number, reason?: string) {
  try {
    const valid = code && (code === 1000 || (code >= 3000 && code <= 4999));
    if (valid) ws.close(code, reason || "");
    else ws.close(1000);
  } catch {}
}

Deno.serve({ port: PORT, hostname: "0.0.0.0" }, async (req) => {
  try {
    const url = new URL(req.url);

    if (req.headers.get("upgrade")?.toLowerCase() === "websocket") {
      const { socket: client, response } = Deno.upgradeWebSocket(req);
      client.binaryType = "arraybuffer";
      const upstream = new WebSocket(`wss://${BACKEND_HOST}${url.pathname}${url.search}`);
      upstream.binaryType = "arraybuffer";

      const pending: (string | ArrayBuffer)[] = [];
      upstream.onopen = () => {
        while (pending.length) {
          const msg = pending.shift();
          if (msg !== undefined) upstream.send(msg);
        }
      };
      client.onmessage = (e) => {
        if (upstream.readyState === WebSocket.OPEN) upstream.send(e.data);
        else if (upstream.readyState === WebSocket.CONNECTING) pending.push(e.data);
      };
      upstream.onmessage = (e) => {
        if (client.readyState === WebSocket.OPEN) client.send(e.data);
      };
      client.onclose = (e) => safeClose(upstream, e.code, e.reason);
      upstream.onclose = (e) => safeClose(client, e.code, e.reason);
      client.onerror = () => safeClose(upstream);
      upstream.onerror = () => safeClose(client);

      return response;
    }

    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS });
    }

    const isBackend = url.pathname.startsWith("/api/") || url.pathname.startsWith("/webhook/");
    const targetHost = isBackend ? BACKEND_HOST : FRONTEND_HOST;
    const targetUrl = `https://${targetHost}${url.pathname}${url.search}`;

    const headers = new Headers(req.headers);
    headers.set("host", targetHost);
    headers.delete("cf-connecting-ip");
    headers.delete("x-forwarded-for");
    headers.delete("x-forwarded-host");
    headers.delete("accept-encoding");
    headers.delete("if-none-match");
    headers.delete("if-modified-since");

    const init: RequestInit = { method: req.method, headers, redirect: "follow" };
    if (!["GET", "HEAD"].includes(req.method)) init.body = req.body;

    const res = await fetch(targetUrl, init);
    const respHeaders = new Headers(res.headers);
    respHeaders.delete("content-encoding");
    respHeaders.delete("content-length");
    respHeaders.delete("etag");
    if (isBackend) {
      Object.entries(CORS).forEach(([k, v]) => respHeaders.set(k, v));
    }

    if (url.pathname === "/js/core/api.js" && res.status === 200) {
      const host = req.headers.get("x-forwarded-host") || req.headers.get("host") || url.host;
      const publicOrigin = `https://${host}`;
      const text = (await res.text()).replaceAll(`https://${BACKEND_HOST}`, publicOrigin);
      respHeaders.set("cache-control", "no-store");
      return new Response(text, { status: 200, headers: respHeaders });
    }

    const body = [101, 204, 205, 304].includes(res.status) ? null : res.body;
    return new Response(body, { status: res.status, statusText: res.statusText, headers: respHeaders });
  } catch (err) {
    return new Response(JSON.stringify({ ok: false, error: String(err) }), {
      status: 502,
      headers: { "Content-Type": "application/json", ...CORS },
    });
  }
});
