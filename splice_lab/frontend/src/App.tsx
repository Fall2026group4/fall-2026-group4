import { SourceChip } from './components/ui';
import { shortHash } from './lib/format';
import { AppState, useApp } from './lib/state';
import { Conclusions } from './sections/Conclusions';
import { Gemma } from './sections/Gemma';
import { Intro } from './sections/Intro';
import { Methods } from './sections/Methods';
import { Properties } from './sections/Properties';
import { SpliceLab } from './sections/SpliceLab';

const NAV = [
  ['question', 'Question'],
  ['lab', 'Splice Lab'],
  ['properties', 'Four properties'],
  ['methods', 'Methods'],
  ['gemma', 'Gemma'],
  ['conclusions', 'Conclusions'],
];

function StatusBar() {
  const { mode, health, forceRecorded, setForceRecorded, fallback } = useApp();
  const why =
    mode === 'live'
      ? `verified ${shortHash(String(health?.provenance?.code_hash ?? ''))}`
      : health?.status === 'ok' && !health.verified
        ? `backend not verified: ${health.verification?.reason ?? ''}`
        : forceRecorded
          ? 'recordings selected'
          : health?.status === 'starting'
            ? 'backend starting'
            : 'backend unreachable';
  return (
    <div className="flex items-center gap-3">
      <span className="hidden max-w-[16rem] truncate font-mono text-xs text-faint 2xl:inline" title={why}>{why}</span>
      <span title={why}><SourceChip mode={mode} /></span>
      {fallback && (
        <button type="button" className="font-mono text-xs text-faint underline-offset-4 hover:text-fg hover:underline" onClick={() => setForceRecorded(!forceRecorded)}>
          {forceRecorded ? 'use live' : 'use recordings'}
        </button>
      )}
    </div>
  );
}

function Page() {
  const { loadError, research } = useApp();
  return (
    <>
      <header className="sticky top-0 z-10 border-b border-line bg-bg/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-page items-center justify-between gap-6 px-6">
          <a href="#question" className="font-mono text-sm">
            splice<span className="text-sae">/</span>lab
          </a>
          <nav aria-label="Sections" className="hidden gap-4 whitespace-nowrap text-sm text-mute lg:flex">
            {NAV.map(([id, label], i) => (
              <a key={id} href={`#${id}`} className="hover:text-fg">
                <span className="num mr-1 text-faint">{String(i + 1).padStart(2, '0')}</span>
                {label}
              </a>
            ))}
          </nav>
          <StatusBar />
        </div>
      </header>
      <main className="mx-auto max-w-page px-6">
        {loadError && <p className="mt-6 text-bad">{loadError}</p>}
        <Intro />
        <SpliceLab />
        <Properties />
        <Methods />
        <Gemma />
        <Conclusions />
        <footer className="border-t border-line py-10 text-xs text-faint">
          <p>
            Every number on this page is either computed live by the verified backend, replayed from its recorded output, or read from a
            committed research result file (export from revision <span className="num">{shortHash(research?.generated_from_git_revision)}</span>). Manuscript:{' '}
            <span className="font-mono">{research?.manuscript}</span>.
          </p>
        </footer>
      </main>
    </>
  );
}

export function App() {
  return (
    <AppState>
      <Page />
    </AppState>
  );
}
