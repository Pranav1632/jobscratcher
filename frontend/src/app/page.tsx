import { ScoutClient } from "@/components/ScoutClient";

export default function HomePage() {
  return (
    <div className="flex min-h-screen flex-col bg-[#fafafa]">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="sticky top-0 z-30 border-b border-[#eaeaea] bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <span
              aria-hidden="true"
              className="flex h-7 w-7 items-center justify-center rounded-md bg-neutral-950 text-white"
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
                <path d="M8 1.5L15 13.5H1L8 1.5Z" />
              </svg>
            </span>
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-base font-semibold tracking-tight text-neutral-950 sm:text-lg">
                Talent Market Scout
              </h1>
              <span className="hidden text-xs text-neutral-400 sm:inline">/</span>
              <span className="hidden text-xs font-medium text-neutral-500 sm:inline">
                Joveo LangGraph Agent
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#eaeaea] bg-neutral-50 px-2.5 py-1 text-[11px] font-medium text-neutral-700">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
              SSE · HITL · Semantic Graph
            </span>
          </div>
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6"
      >
        <ScoutClient />
      </main>

      <footer className="border-t border-[#eaeaea] bg-white py-4">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-neutral-500 sm:px-6">
          <span>Talent Market Scout · LangGraph + Gemini + OpenWebNinja JSearch</span>
          <span>Every metric traces to live job postings</span>
        </div>
      </footer>
    </div>
  );
}
