import { useEffect, useRef, useState } from "react";
import TopBar from "./components/TopBar";
import SearchHome from "./components/SearchHome";
import AnswerBlock from "./components/AnswerBlock";
import BottomInput from "./components/BottomInput";
import { askStream } from "./lib/api";
import { clearTurns, loadTurns, saveTurns } from "./lib/storage";
import type { Turn } from "./lib/types";

const RETRIEVE_K = 4;

function App() {
  const [turns, setTurns] = useState<Turn[]>(loadTurns);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  useEffect(() => {
    saveTurns(turns);
  }, [turns]);

  function updateLastTurn(patch: Partial<Turn> | ((t: Turn) => Partial<Turn>)) {
    setTurns((prev) => {
      const next = [...prev];
      const last = next.length - 1;
      const delta = typeof patch === "function" ? patch(next[last]) : patch;
      next[last] = { ...next[last], ...delta };
      return next;
    });
  }

  async function handleAsk(question: string) {
    const history = turns
      .filter((t): t is Turn & { answer: string } => typeof t.answer === "string")
      .map((t) => ({ question: t.question, answer: t.answer }));

    setTurns((prev) => [...prev, { question, loading: true }]);
    try {
      await askStream(question, RETRIEVE_K, history, {
        onMeta: (meta) => updateLastTurn({ loading: false, answer: "", cites: meta.cites }),
        onToken: (text) => updateLastTurn((t) => ({ answer: (t.answer ?? "") + text })),
      });
    } catch (e) {
      updateLastTurn({ loading: false, error: e instanceof Error ? e.message : "Something went wrong." });
    }
  }

  const isLoading = turns.length > 0 && !!turns[turns.length - 1].loading;

  return (
    <div className="flex h-screen flex-col bg-platinum">
      <TopBar
        onClear={() => {
          setTurns([]);
          clearTurns();
        }}
        showClear={turns.length > 0}
      />

      {turns.length === 0 ? (
        <SearchHome onSubmit={handleAsk} />
      ) : (
        <>
          <div className="flex-1 overflow-y-auto px-4 sm:px-8">
            <div className="mx-auto max-w-3xl">
              {turns.map((t, i) => (
                <AnswerBlock key={i} turn={t} />
              ))}
              <div ref={bottomRef} />
            </div>
          </div>
          <BottomInput onSubmit={handleAsk} disabled={isLoading} />
        </>
      )}
    </div>
  );
}

export default App;
