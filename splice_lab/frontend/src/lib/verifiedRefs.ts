import { useEffect, useState } from 'react';

export interface VerifiedRef { kl: number; dce: number; top1?: number; tol: number; n_docs?: number }
interface Row { sae_id: string; passed: boolean; reference_kl_mean: number; reference_delta_ce: number; reference_top1_agreement?: number | null }
interface Report { tolerances: { nats: number }; gates: { id: string; details: { rows?: Row[] } }[]; n_validation_docs?: number }

let cache: Promise<Record<string, VerifiedRef>> | null = null;

/** Per-checkpoint research values, as reproduced by the verification gate (G9 base, G12 other families). */
export function useVerifiedRefs() {
  const [refs, setRefs] = useState<Record<string, VerifiedRef>>({});
  useEffect(() => {
    cache ??= fetch('/verification_report.json')
      .then((r) => (r.ok ? (r.json() as Promise<Report>) : Promise.reject()))
      .then((rep) => {
        const out: Record<string, VerifiedRef> = {};
        for (const g of rep.gates.filter((x) => x.id === 'G9' || x.id === 'G12'))
          for (const row of g.details.rows ?? [])
            if (row.passed)
              out[row.sae_id] = {
                kl: row.reference_kl_mean,
                dce: row.reference_delta_ce,
                top1: row.reference_top1_agreement ?? undefined,
                tol: rep.tolerances.nats,
                n_docs: rep.n_validation_docs,
              };
        return out;
      })
      .catch(() => ({}));
    cache.then(setRefs);
  }, []);
  return refs;
}
