"use client";

import { useEffect, useState } from "react";
import { Leaf } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { getJSON, SupportedClass } from "@/lib/api";

export function SupportedClasses() {
  const [classes, setClasses] = useState<SupportedClass[] | null>(null);
  const [grainHeads, setGrainHeads] = useState(false);
  useEffect(() => {
    getJSON<{ available: boolean; grain_head_recognition?: boolean; classes: SupportedClass[] }>("/classes")
      .then(result => { setClasses(result.available ? result.classes : []); setGrainHeads(!!result.grain_head_recognition); })
      .catch(() => setClasses([]));
  }, []);
  if (!classes?.length) return null;

  const groups = new Map<string, string[]>();
  for (const item of classes) groups.set(item.crop, [...(groups.get(item.crop) || []), item.condition]);
  const rice = groups.get("Rice") || [];
  const healthyRiceMissing = rice.length > 0 && !rice.some(condition => condition.toLowerCase() === "healthy");

  return <Card><CardContent>
    <div className="flex items-center gap-2"><Leaf size={19} className="text-emerald-800"/><h3 className="font-semibold">Supported conditions</h3></div>
    <p className="mt-2 text-sm leading-6 text-stone-500">The current model recognizes {classes.length} crop-condition classes. Photos outside these classes may be withheld.</p>
    {healthyRiceMissing && <p className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm leading-6 text-amber-900">Healthy paddy/rice is not a trained class in this model.</p>}
    {rice.includes("Healthy") && <p className="mt-3 text-sm leading-6 text-emerald-800">Healthy paddy is supported for leaf close-ups.{grainHeads && " Grain heads can be recognized, but their health cannot yet be assessed reliably."}</p>}
    <details className="mt-4 text-sm"><summary className="cursor-pointer font-semibold text-emerald-800">View all supported classes</summary>
      <div className="mt-4 space-y-3">{[...groups].map(([crop, conditions]) => <div key={crop} className="border-t border-stone-100 pt-3"><strong>{crop}</strong><p className="mt-1 leading-6 text-stone-500">{conditions.join(" · ")}</p></div>)}</div>
    </details>
  </CardContent></Card>;
}
