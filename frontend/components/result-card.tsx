import { ArrowUpRight, CircleAlert, CircleCheck, Sprout } from "lucide-react";
import { Card } from "@/components/ui/card";
import { percent, Prediction } from "@/lib/api";
import { careFor } from "@/lib/care";

export function ResultCard({ result }: { result: Prediction }) {
  const { accepted, crop, condition } = result;
  const care = accepted && crop && condition ? careFor(crop, condition) : null;
  const irrelevant = result.rejection_kind === "irrelevant";
  const grainHead = result.photo_subject === "grain_head";
  const Icon = accepted ? CircleCheck : CircleAlert;
  return (
    <Card className="overflow-hidden">
      <header className={accepted ? "bg-[#153f32] p-6 text-white" : "bg-[#fff0cd] p-6 text-[#50380b]"}>
        <div className="flex flex-wrap items-center gap-2 text-sm font-semibold">
          <Icon size={18} />{accepted ? "Analysis accepted" : grainHead ? "Grain heads recognized · Health undetermined" : irrelevant ? "Irrelevant image" : "Prediction withheld"}
          {result.is_mock && <span className="rounded-full bg-amber-100 px-2 py-1 text-xs text-amber-950">Mock result</span>}
        </div>
        {accepted ? (
          <div className="mt-3 flex flex-wrap items-baseline justify-between gap-3">
            <h3 className="font-serif text-3xl">{crop} · {condition}</h3>
            <p className="text-sm">Model confidence <strong className="ml-1 tabular-nums">{percent(result.confidence)}</strong></p>
          </div>
        ) : <p className="mt-3 text-sm leading-6">{result.rejection_reason}</p>}
      </header>
      <div className={irrelevant ? "hidden" : "p-5 sm:p-6"}>
        {care ? (
          <section>
            <h3 className="flex items-center gap-2 font-serif text-2xl text-emerald-950"><Sprout size={21} />{result.is_mock ? "Example care summary" : "Care summary"}</h3>
            <p className="mt-1 text-sm text-stone-600">Reference guidance for this crop and condition.</p>
            <dl className="mt-4 grid gap-4 sm:grid-cols-2">
              <CareStep title="Check now" text={care.inspect} />
              <CareStep title="Follow up" text={care.followUp} />
            </dl>
            <a href={care.url} target="_blank" rel="noreferrer" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-emerald-800 underline underline-offset-4">{care.source}<ArrowUpRight size={15}/></a>
          </section>
        ) : !irrelevant && <section><h3 className="font-semibold">Next step</h3><p className="mt-1 text-sm leading-6 text-stone-600">{grainHead ? "For a leaf health check, upload a close-up of one leaf from the same plant. For symptoms on the grain head itself, show this photo to a local agricultural extension officer." : "Try a daylight close-up of one leaf. If symptoms persist, show the plant and field photos to a local agricultural extension officer."}</p></section>}
        {!irrelevant && <details className="mt-5 border-t border-stone-200 pt-4">
          <summary className="cursor-pointer text-sm font-semibold text-stone-700">Detection signals</summary>
          <p className="mt-2 text-xs text-stone-600">Energy and distance measure familiarity. Energy can be negative.</p>
          <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-3">
            <Signal label="OOD energy score" value={result.energy_score?.toFixed(2)} />
            <Signal label="Mahalanobis distance" value={result.mahalanobis_distance?.toFixed(2)} />
            <Signal label="Inference time" value={result.inference_time_ms == null ? undefined : `${result.inference_time_ms.toFixed(1)} ms`} />
          </dl>
        </details>}
      </div>
    </Card>
  );
}

function CareStep({ title, text }: { title: string; text: string }) {
  return <div className="rounded-xl bg-[#f2f6ef] p-4"><dt className="font-semibold text-emerald-950">{title}</dt><dd className="mt-1 text-sm leading-6 text-stone-700">{text}</dd></div>;
}

function Signal({ label, value }: { label: string; value?: string }) {
  return <div><dt className="text-xs text-stone-600">{label}</dt><dd className="mt-1 font-semibold tabular-nums">{value ?? "Unavailable"}</dd></div>;
}
