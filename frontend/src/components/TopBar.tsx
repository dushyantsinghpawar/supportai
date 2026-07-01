import { GraduationCap, RotateCcw } from "lucide-react";

export default function TopBar({ onClear, showClear }: { onClear: () => void; showClear: boolean }) {
  return (
    <header className="flex items-center justify-between border-b border-mist bg-white px-4 py-3 sm:px-8">
      <div className="flex items-center gap-2 font-semibold text-ink">
        <GraduationCap className="h-5 w-5 text-clay" strokeWidth={2.25} />
        SupportAI
      </div>
      {showClear && (
        <button
          onClick={onClear}
          className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm text-ink/60 transition hover:bg-platinum hover:text-ink"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          New chat
        </button>
      )}
    </header>
  );
}
