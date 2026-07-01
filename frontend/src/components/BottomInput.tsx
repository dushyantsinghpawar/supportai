import { useState, type FormEvent } from "react";
import { Send } from "lucide-react";

export default function BottomInput({ onSubmit, disabled }: { onSubmit: (q: string) => void; disabled: boolean }) {
  const [value, setValue] = useState("");

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setValue("");
  }

  return (
    <div className="border-t border-mist bg-white/90 px-4 py-3 backdrop-blur sm:px-8">
      <form
        onSubmit={handleSubmit}
        className="mx-auto flex max-w-3xl items-center gap-2 rounded-full border border-mist bg-white px-4 py-2.5 shadow-sm transition focus-within:border-clay focus-within:ring-2 focus-within:ring-clay/15"
      >
        <input
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="Ask a follow-up question..."
          disabled={disabled}
          className="flex-1 text-sm text-ink outline-none placeholder:text-ink/35 disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-clay text-white transition hover:brightness-95 disabled:opacity-30"
        >
          <Send className="h-3.5 w-3.5" />
        </button>
      </form>
    </div>
  );
}
