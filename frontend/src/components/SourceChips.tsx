import type { Cite } from "../lib/types";
import { citationOrder, humanizeDocId } from "../lib/citations";

export default function SourceChips({ cites }: { cites: Cite[] }) {
  const order = citationOrder(cites);
  if (!order.length) return null;
  const byDoc = new Map(cites.map((c) => [c.doc_id, c]));

  return (
    <div className="flex gap-2 overflow-x-auto pb-1">
      {order.map((docId, i) => {
        const c = byDoc.get(docId)!;
        return (
          <div
            key={docId}
            id={`source-${docId}`}
            className="flex w-52 shrink-0 flex-col gap-1 rounded-xl border border-mist bg-white p-3 transition hover:border-clay/50"
          >
            <div className="flex items-center gap-1.5">
              <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-clay text-[10px] font-semibold text-white">
                {i + 1}
              </span>
              <span className="truncate text-xs font-medium text-ink/80">{humanizeDocId(docId)}</span>
            </div>
            <p className="line-clamp-3 text-[11px] leading-snug text-ink/50">{c.text}</p>
          </div>
        );
      })}
    </div>
  );
}
