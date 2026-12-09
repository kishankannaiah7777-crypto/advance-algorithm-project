import { ShieldAlert } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { Evaluation, percent } from "@/lib/api";

export function ExternalEvaluation({ results }: { results: Evaluation["external_known"] }) {
  const plantdoc = results.plantdoc_known;
  const digitalGreen = results.digital_green_known;
  if (!plantdoc && !digitalGreen) return null;
  return <Card className="mt-6 border-amber-200 bg-amber-50/60"><CardContent>
    <div className="flex items-start gap-3"><ShieldAlert className="mt-0.5 shrink-0 text-amber-700" size={21}/><div>
      <h2 className="text-lg font-semibold text-amber-950">External field-image check</h2>
      <p className="mt-1 text-sm leading-6 text-amber-900/80">Images from separate sources differ substantially from the training set. These measured results are important when judging whether the model is ready for field use.</p>
    </div></div>
    <div className="mt-5 grid gap-3 sm:grid-cols-2">
      {plantdoc && <Result label="PlantDoc known class" count={plantdoc.count} accuracy={plantdoc.accuracy}/>}
      {digitalGreen && <Result label="Digital Green known class" count={digitalGreen.count} accuracy={digitalGreen.accuracy}/>}
    </div>
  </CardContent></Card>;
}

function Result({ label, count, accuracy }: { label: string; count: number; accuracy: number | null }) {
  return <div className="rounded-xl border border-amber-200 bg-white/80 p-4">
    <p className="text-xs font-bold uppercase tracking-widest text-amber-900/65">{label}</p>
    <p className="mt-2 text-2xl font-semibold text-amber-950">{percent(accuracy)}</p>
    <p className="mt-1 text-sm text-amber-900/70">{count} mapped images</p>
  </div>;
}
