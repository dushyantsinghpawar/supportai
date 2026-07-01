import type { Turn } from "./types";

const KEY = "supportai:turns";

export function loadTurns(): Turn[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as Turn[];
    // A turn stuck mid-stream when the page was closed can never resume —
    // surface it as an error instead of a permanently spinning loader.
    return parsed.map((t) =>
      t.loading ? { ...t, loading: false, error: "Interrupted — please ask again." } : t
    );
  } catch {
    return [];
  }
}

export function saveTurns(turns: Turn[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(turns));
  } catch {
    // Storage full/unavailable (e.g. private browsing) — conversation just won't persist.
  }
}

export function clearTurns(): void {
  try {
    localStorage.removeItem(KEY);
  } catch {
    // ignore
  }
}
