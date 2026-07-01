import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";
import type { Cite, Turn } from "../lib/types";
import { citationOrder, segmentAnswer, splitParagraphs } from "../lib/citations";
import SourceChips from "./SourceChips";

function renderBoldSpans(text: string, keyPrefix: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    return <span key={key}>{part}</span>;
  });
}

function renderParagraph(paragraph: string, cites: Cite[], keyPrefix: string): ReactNode[] {
  const docIdByNumber = new Map(citationOrder(cites).map((id, i) => [i + 1, id]));
  const segments = segmentAnswer(paragraph, cites);
  return segments.map((seg, i) => {
    const key = `${keyPrefix}-${i}`;
    if (seg.type === "citation") {
      const docId = docIdByNumber.get(seg.n);
      return (
        <a
          key={key}
          href={`#source-${docId}`}
          onClick={(e) => {
            e.preventDefault();
            document.getElementById(`source-${docId}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }}
          className="ml-0.5 inline-flex h-3.5 w-3.5 items-center justify-center rounded-full bg-sand/50 align-super text-[9px] leading-none font-semibold text-ink/70 no-underline hover:bg-sand/80"
        >
          {seg.n}
        </a>
      );
    }
    return renderBoldSpans(seg.value, key);
  });
}

export default function AnswerBlock({ turn }: { turn: Turn }) {
  const paragraphs = turn.answer ? splitParagraphs(turn.answer) : [];

  return (
    <div className="border-b border-mist/60 py-6 first:pt-4 last:border-0">
      <h2 className="text-lg font-semibold text-ink sm:text-xl">{turn.question}</h2>

      {turn.loading && (
        <div className="mt-4 flex items-center gap-2 text-sm text-ink/40">
          <Loader2 className="h-4 w-4 animate-spin" />
          Searching policies and composing an answer...
        </div>
      )}

      {turn.error && (
        <div className="mt-4 rounded-xl border border-clay/30 bg-clay/10 px-4 py-3 text-sm text-clay">
          {turn.error}
        </div>
      )}

      {!turn.loading && turn.cites && turn.cites.length > 0 && (
        <div className="mt-4">
          <SourceChips cites={turn.cites} />
        </div>
      )}

      {!turn.loading && paragraphs.length > 0 && (
        <div className="mt-4 space-y-3 rounded-2xl border border-mist/70 bg-white p-5 text-[15px] leading-7 text-ink/80">
          {paragraphs.map((p, i) => (
            <p key={i}>{renderParagraph(p, turn.cites ?? [], `p${i}`)}</p>
          ))}
        </div>
      )}
    </div>
  );
}
