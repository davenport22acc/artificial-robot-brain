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

export default async function handler(req, res) {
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

  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(req.query)) {
    if (key === "route" || value == null) continue;
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) params.append(key, item);
  }
  const query = params.toString();
  const upstream = await fetch(
    `${origin.replace(/\/$/, "")}/${route}${query ? `?${query}` : ""}`,
    {
      method: req.method,
      headers: {
        authorization: `Bearer ${token}`,
        ...(req.method === "POST" ? { "content-type": "application/json" } : {}),
      },
      body: req.method === "POST" ? JSON.stringify(req.body ?? {}) : undefined,
    },
  );
  const text = await upstream.text();
  res.status(upstream.status);
  res.setHeader(
    "content-type",
    upstream.headers.get("content-type") || "application/json",
  );
  res.send(text);
}
