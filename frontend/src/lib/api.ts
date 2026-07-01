import type { Cite } from "./types";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export interface HistoryTurn {
  question: string;
  answer: string;
}

interface StreamCallbacks {
  onMeta: (meta: { expanded_query: string; cites: Cite[] }) => void;
  onToken: (text: string) => void;
}

/**
 * Consumes the /ask/stream Server-Sent Events endpoint. fetch() (not
 * EventSource) is used because EventSource only supports GET requests, and
 * this needs to POST a JSON body.
 */
export async function askStream(
  question: string,
  k: number,
  history: HistoryTurn[],
  cb: StreamCallbacks
): Promise<void> {
  const res = await fetch(`${API_URL}/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, k, history }),
  });
  if (!res.ok || !res.body) {
    const body = await res.text().catch(() => "");
    throw new Error(`Request failed (${res.status}): ${body || res.statusText}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex: number;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);

      const eventType = rawEvent.match(/^event: (.+)$/m)?.[1];
      const dataLine = rawEvent.match(/^data: (.+)$/m)?.[1];
      if (!eventType || !dataLine) continue;
      const data = JSON.parse(dataLine);

      if (eventType === "meta") cb.onMeta(data);
      else if (eventType === "token") cb.onToken(data.text);
      else if (eventType === "error") throw new Error(data.message ?? "Generation failed");
      // "done" needs no handling — the stream ending is the real signal.
    }
  }
}
