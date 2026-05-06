const BASE = '/api';

async function req(method, path, body, isFile = false) {
  const opts = { method };
  if (body && !isFile) {
    opts.headers = { 'Content-Type': 'application/json' };
    opts.body = JSON.stringify(body);
  } else if (isFile) {
    opts.body = body; // FormData
  }
  const res = await fetch(`${BASE}${path}`, opts);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  status:         ()            => req('GET',  '/status'),
  generate:       (query, debug)=> req('POST', '/generate',   { query, debug }),
  ragToggle:      (enabled)     => req('POST', '/rag/toggle', { enabled }),
  ragRebuild:     ()            => req('POST', '/rag/rebuild'),
  ingest:         (formData)    => req('POST', '/ingest', formData, true),
  ingestStatus:   ()            => req('GET',  '/ingest/status'),
  feedback:       (prompt, command, correction) =>
                                   req('POST', '/feedback', { prompt, command, correction: correction || null }),
  train:          ()            => req('POST', '/train'),
};
