import { ScoutClient } from "@/components/ScoutClient";

export default function HomePage() {
  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div>
            <p className="text-xs font-semibold tracking-wider text-indigo-600 uppercase">
              Joveo · LangGraph + Gemini + JSearch
            </p>
            <h1 className="text-xl font-bold text-slate-900 sm:text-2xl">
              Talent Market Scout Agent
            </h1>
          </div>
          <span className="hidden rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600 sm:inline-block">
            Next.js + FastAPI HITL UI
          </span>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        <ScoutClient />
      </main>

      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        Evidence-backed talent market briefs · Every metric traces to live job postings
      </footer>
    </div>
  );
}
