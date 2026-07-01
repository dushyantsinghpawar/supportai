import type { Cite } from "./types";

// Matches a whole [..] or (..) enclosure that contains at least one
// doc_id#chunkN — the LLM doesn't always follow the bracket instruction in
// the prompt, so both enclosures are accepted. The inner group is permissive
// because the LLM sometimes packs multiple citations into one enclosure,
// comma-separated (e.g. "[a.txt#chunk1, b.txt#chunk2]"); DOC_ID_RE below
// pulls each one out individually.
const CITATION_RE = /[(\[]([^)\]]*#chunk\d+[^)\]]*)[)\]]/g;
const DOC_ID_RE = /[\w./-]+#chunk\d+/g;

export function humanizeDocId(docId: string): string {
  const name = docId.split("#")[0].replace(/\.[^/.]+$/, "");
  return name.replace(/[_-]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Unique doc_ids in first-seen (= relevance) order. */
export function citationOrder(cites: Cite[]): string[] {
  const order: string[] = [];
  for (const c of cites) {
    if (!order.includes(c.doc_id)) order.push(c.doc_id);
  }
  return order;
}

export type AnswerSegment = { type: "text"; value: string } | { type: "citation"; n: number };

/** Split an answer into text/citation segments, mapping raw doc_id markers to [n]. */
export function segmentAnswer(answer: string, cites: Cite[]): AnswerSegment[] {
  const indexOf = new Map(citationOrder(cites).map((id, i) => [id, i + 1]));
  const segments: AnswerSegment[] = [];
  let lastIndex = 0;

  for (const match of answer.matchAll(CITATION_RE)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      // Trim trailing whitespace so the badge sits flush against the preceding
      // word instead of floating with a visible gap — spacing comes from the
      // badge's own margin, not from the source text's whitespace.
      const text = answer.slice(lastIndex, start).replace(/\s+$/, "");
      if (text) segments.push({ type: "text", value: text });
    }
    for (const idMatch of match[1].matchAll(DOC_ID_RE)) {
      const n = indexOf.get(idMatch[0]);
      if (n) segments.push({ type: "citation", n });
    }
    lastIndex = start + match[0].length;
  }
  if (lastIndex < answer.length) segments.push({ type: "text", value: answer.slice(lastIndex) });
  return segments;
}

export function splitParagraphs(answer: string): string[] {
  return answer
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter(Boolean);
}
