import { examples, research } from './lib/format';
import { Architecture } from './sections/Architecture';
import { Limitations } from './sections/Limitations';
import { NextToken } from './sections/NextToken';
import { Overview } from './sections/Overview';
import { Results } from './sections/Results';

const NAV = [
  ['overview', 'Overview'],
  ['architecture', 'Architecture'],
  ['next-token', 'Next-token prediction'],
  ['results', 'Results'],
  ['limitations', 'Limitations'],
];

export function App() {
  return (
    <>
      <header className="sticky top-0 z-10 border-b border-line bg-bg/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-page items-center justify-between gap-6 px-6">
          <a href="#overview" className="font-semibold">SAE Faithfulness</a>
          <nav aria-label="Sections" className="hidden gap-6 text-sm text-mute md:flex">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} className="hover:text-fg">{label}</a>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-page px-6">
        <Overview />
        <Architecture />
        <NextToken />
        <Results />
        <Limitations />
      </main>
      <footer className="mx-auto max-w-page border-t border-line px-6 py-8 text-xs text-faint">
        All numbers come from committed research result files (exported at repository revision{' '}
        <span className="font-mono">{research.generated_from_git_revision.slice(0, 8)}</span>) or from the verified next-token examples
        (built {examples.generated_utc.slice(0, 10)}). Hover a number to see its source file.
      </footer>
    </>
  );
}
