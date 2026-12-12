const BACKEND_HOST = "life-os-backend.mahdikhoshghadam85.workers.dev";
const FRONTEND_HOST = "life-os-app-8nw.pages.dev";
const PORT = Number(Deno.env.get("PORT") || "10000");

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

// کش ۵ دقیقه‌ای فایل‌های استاتیک (HTML/CSS/JS) در رم سرور برای جلوگیری از گیر کردن انتقال
const staticCache = new Map<string, { body: Uint8Array; type: string; ts: number }>();
const CACHE_TTL_MS = 5 * 60 * 1000;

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

    // ۱. پل WebSocket برای مکالمه زنده با J.A.R.V.I.S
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

    // ۲. پاسخ CORS
    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS });
    }

    const isBackend = url.pathname.startsWith("/api/") || url.pathname.startsWith("/webhook/");

    // ۳. درخواست‌های بک‌اند (/api و /webhook) با هدرهای تمیز
    if (isBackend) {
      const targetUrl = `https://${BACKEND_HOST}${url.pathname}${url.search}`;
      const outHeaders = new Headers();
      const auth = req.headers.get("authorization");
      const ct = req.headers.get("content-type");
      if (auth) outHeaders.set("authorization", auth);
      if (ct) outHeaders.set("content-type", ct);

      const init: RequestInit = { method: req.method, headers: outHeaders, redirect: "follow" };
      if (!["GET", "HEAD"].includes(req.method)) init.body = await req.arrayBuffer();

      const res = await fetch(targetUrl, init);
      const data = new Uint8Array(await res.arrayBuffer());
      const respHeaders = new Headers(CORS);
      respHeaders.set("content-type", res.headers.get("content-type") || "application/json");
      respHeaders.set("content-length", String(data.byteLength));
      return new Response(data, { status: res.status, headers: respHeaders });
    }

    // ۴. فایل‌های ظاهر پلنر (HTML / CSS / JS) با بافر کامل و کش رم
    const cacheKey = url.pathname;
    const hit = staticCache.get(cacheKey);
    if (hit && Date.now() - hit.ts < CACHE_TTL_MS) {
      return new Response(hit.body, {
        status: 200,
        headers: {
          "content-type": hit.type,
          "content-length": String(hit.body.byteLength),
          "cache-control": cacheKey === "/sw.js" ? "no-store" : "public, max-age=300",
        },
      });
    }

    const targetUrl = `https://${FRONTEND_HOST}${url.pathname}${url.search}`;
    const res = await fetch(targetUrl, { redirect: "follow" });
    const rawBuf = new Uint8Array(await res.arrayBuffer());
    const contentType = res.headers.get("content-type") || "application/octet-stream";

    let finalBody = rawBuf;
    if (cacheKey === "/js/core/api.js" && res.status === 200) {
      const host = req.headers.get("x-forwarded-host") || req.headers.get("host") || url.host;
      const publicOrigin = `https://${host}`;
      const text = new TextDecoder().decode(rawBuf).replaceAll(`https://${BACKEND_HOST}`, publicOrigin);
      finalBody = new TextEncoder().encode(text);
    }

    if (res.status === 200) {
      staticCache.set(cacheKey, { body: finalBody, type: contentType, ts: Date.now() });
    }

    return new Response(finalBody, {
      status: res.status,
      headers: {
        "content-type": contentType,
        "content-length": String(finalBody.byteLength),
        "cache-control": cacheKey === "/sw.js" ? "no-store" : "public, max-age=300",
      },
    });
  } catch (err) {
    return new Response(JSON.stringify({ ok: false, error: String(err) }), {
      status: 502,
      headers: { "Content-Type": "application/json", ...CORS },
    });
  }
});
