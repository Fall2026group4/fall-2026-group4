import data from '../../../data/generation_recordings.json';
import type { GenLength, Generation, ModelKey } from './types';

/** Outputs recorded with the verified generation code (splice_lab/scripts/build_generation_recordings.py) for the
 *  suggested prompts. Shown only when live generation is unavailable, labelled "Recorded output (not live)". */
type Entry = { model: ModelKey; text: string; max_new: number; result: Generation };
const ENTRIES = (data as unknown as { entries: Entry[] }).entries;

export function recorded(model: ModelKey, text: string, maxNew: GenLength): Generation | null {
  const t = text.trimEnd();
  return ENTRIES.find((e) => e.model === model && e.text === t && e.max_new === maxNew)?.result ?? null;
}
