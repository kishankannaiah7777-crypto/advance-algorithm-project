import { Card, CardContent } from "@/components/ui/card";
import { ConditionAudit, percent } from "@/lib/api";

export function ConditionComparison({ audit }: { audit: ConditionAudit }) {
  const { before, after } = audit.overall;
  return <Card className="mb-6"><CardContent>
    <h2 className="text-lg font-semibold">Live crop and condition accuracy</h2>
    <p className="mt-2 text-sm leading-6 text-stone-600">On {after.photos.toLocaleString()} labeled photos, the previous model gave {before.correct.toLocaleString()} correct diagnoses ({percent(before.correct / before.photos)}). The current model gave {after.correct.toLocaleString()} ({percent(after.correct / after.photos)}), with {after.wrong} wrong and {after.withheld} withheld. A diagnosis counts as correct when both crop and condition match.</p>
    <details className="mt-4 text-sm">
      <summary className="cursor-pointer font-semibold text-emerald-800">Results by crop and condition</summary>
      <div className="mt-3 overflow-x-auto"><table className="w-full text-left tabular-nums">
        <thead><tr>{["Condition", "Photos", "Previously correct", "Now correct", "Now wrong", "Now withheld"].map(col => <th key={col} className="px-2 py-2">{col}</th>)}</tr></thead>
        <tbody>{audit.conditions.map(({ label, before, after }) => <tr key={label} className="border-t border-stone-200"><th scope="row" className="px-2 py-2 font-medium">{label}</th>{[after.photos, before.correct, after.correct, after.wrong, after.withheld].map((value,i) => <td key={i} className="px-2 py-2">{value}</td>)}</tr>)}</tbody>
      </table></div>
    </details>
  </CardContent></Card>;
}
