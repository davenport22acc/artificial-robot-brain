import https from "node:https";

const ROUTES = {
  state: "GET",
  layout: "GET",
  activity: "GET",
  health: "GET",
  observe: "POST",
  outcome: "POST",
  coupling: "POST",
  compare: "POST",
};

const addresses = new Map();

async function ipv4(hostname) {
  const cached = addresses.get(hostname);
  if (cached) return cached;
  const response = await fetch(
    `https://1.1.1.1/dns-query?name=${encodeURIComponent(hostname)}&type=A`,
    { headers: { accept: "application/dns-json" } },
  );
  const data = await response.json();
  const ip = data.Answer?.find((record) => record.type === 1)?.data;
  if (!ip) throw new Error(`No IPv4 address for ${hostname}`);
  addresses.set(hostname, ip);
  return ip;
}

function callBrain(ip, hostname, path, method, headers, body) {
  return new Promise((resolve, reject) => {
    const request = https.request(
      {
        host: ip,
        servername: hostname,
        path,
        method,
        headers: { ...headers, host: hostname },
      },
      (response) => {
        const chunks = [];
        response.on("data", (chunk) => chunks.push(chunk));
        response.on("end", () =>
          resolve({
            status: response.statusCode || 502,
            type: response.headers["content-type"] || "application/json",
            body: Buffer.concat(chunks).toString("utf8"),
          }),
        );
      },
    );
    request.on("error", reject);
    if (body) request.write(body);
    request.end();
  });
}

export default async function handler(req, res) {
  try {
    const site = req.headers["sec-fetch-site"];
    if (
      req.method !== "GET" &&
      req.method !== "HEAD" &&
      site &&
      site !== "same-origin" &&
      site !== "none"
    ) {
      res.status(403).json({ detail: "Cross-site request refused" });
      return;
    }

    const route = req.query.route;
    if (typeof route !== "string" || ROUTES[route] !== req.method) {
      res.status(404).json({ detail: "Unknown route" });
      return;
    }

    const origin = process.env.BRAIN_ORIGIN;
    const token = process.env.BRAIN_TOKEN;
    if (!origin || !token) {
      res.status(503).json({ detail: "Brain is not configured" });
      return;
    }

    const target = new URL(origin);
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(req.query)) {
      if (key === "route" || value == null) continue;
      const values = Array.isArray(value) ? value : [value];
      for (const item of values) params.append(key, item);
    }
    const query = params.toString();
    const ip = await ipv4(target.hostname);
    const upstream = await callBrain(
      ip,
      target.hostname,
      `/${route}${query ? `?${query}` : ""}`,
      req.method,
      {
        authorization: `Bearer ${token}`,
        ...(req.method === "POST" ? { "content-type": "application/json" } : {}),
      },
      req.method === "POST" ? JSON.stringify(req.body ?? {}) : undefined,
    );
    res.status(upstream.status);
    res.setHeader("content-type", upstream.type);
    res.send(upstream.body);
  } catch {
    res.status(502).json({ detail: "The brain service could not be reached" });
  }
}
