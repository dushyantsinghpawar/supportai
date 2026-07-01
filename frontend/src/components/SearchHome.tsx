import { useState, type FormEvent } from "react";
import { Send } from "lucide-react";

const EXAMPLE_QUESTIONS = [
  "How can students appeal academic probation?",
  "What GPA do I need to keep my FAFSA aid?",
  "Do I need a VPN to access library databases off campus?",
  "What's the difference between a grade appeal and a probation appeal?",
];

export default function SearchHome({ onSubmit }: { onSubmit: (q: string) => void }) {
  const [value, setValue] = useState("");

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) return;
    onSubmit(trimmed);
    setValue("");
  }

  return (
    <div className="flex flex-1 flex-col items-center justify-center px-4">
      <h1 className="mb-1.5 text-2xl font-semibold text-ink">Ask about academic policies</h1>
      <p className="mb-7 text-sm text-ink/60">
        Answers are grounded in official policy documents, with sources cited.
      </p>

      <form onSubmit={handleSubmit} className="w-full max-w-xl">
        <div className="flex items-center gap-2 rounded-full border border-mist bg-white px-4 py-3 shadow-sm transition focus-within:border-clay focus-within:ring-2 focus-within:ring-clay/15">
          <input
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="Ask a question..."
            autoFocus
            className="flex-1 text-sm text-ink outline-none placeholder:text-ink/35"
          />
          <button
            type="submit"
            disabled={!value.trim()}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-clay text-white transition hover:brightness-95 disabled:opacity-30"
          >
            <Send className="h-3.5 w-3.5" />
          </button>
        </div>
      </form>

      <div className="mt-6 flex max-w-xl flex-wrap justify-center gap-2">
        {EXAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            onClick={() => onSubmit(q)}
            className="rounded-full border border-mist bg-white px-3.5 py-1.5 text-xs text-ink/70 transition hover:border-clay/50 hover:bg-sand/15 hover:text-ink"
          >
            {q}
          </button>
        ))}
      </div>
    </div>
  );
}
