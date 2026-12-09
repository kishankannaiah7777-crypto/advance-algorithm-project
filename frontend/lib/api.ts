export const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8210";
export type Prediction = { accepted: boolean; photo_subject?: "grain_head" | null; crop: string | null; condition: string | null; confidence: number | null; energy_score: number | null; mahalanobis_distance: number | null; rejection_kind?: "irrelevant" | "withheld" | null; rejection_reason: string | null; inference_time_ms: number | null; is_mock: boolean };
export type HistoryRecord = Prediction & { id: number; created_at: string; file_name: string };
export type HistoryPage = { items: HistoryRecord[]; total: number; limit: number; offset: number };
export type HistoryStats = { total: number; accepted: number; rejected: number; mock: number };
export type Health = { status: string; mode: string; model_ready: boolean; detail: string | null };
export type SupportedClass = { label: string; crop: string; condition: string };
type Outcomes = { photos: number; correct: number; wrong: number; withheld: number };
export type ConditionAudit = { overall: { before: Outcomes; after: Outcomes }; conditions: { label: string; before: Outcomes; after: Outcomes }[] };
export type Evaluation = { condition_audit?: ConditionAudit; smoke_test: boolean; known_test_count: number; agricultural_ood_test_count: number; cifar_ood_test_count: number; accuracy: number; macro_f1: number; auroc: number; fpr95: number; confusion_matrix: { labels: string[]; values: number[][] }; risk_coverage: { coverage: number; risk: number }[]; known_test_coverage: number; agricultural_ood_rejection: number; cifar_ood_rejection: number; external_known: Record<string, { count: number; accuracy: number | null }> };
export async function getJSON<T>(path: string): Promise<T> { const response = await fetch(API + path, { cache: "no-store" }); if (!response.ok) throw new Error(`API request failed (${response.status})`); return response.json(); }
export async function predict(image: File, scenario?: string): Promise<Prediction> { const body = new FormData(); body.append("image", image); if (scenario) body.append("mock_scenario", scenario); const response = await fetch(API + "/predict", { method: "POST", body }); if (!response.ok) { const data = await response.json().catch(() => ({})); throw new Error(typeof data.detail === "string" ? data.detail : `Prediction failed (${response.status})`); } return response.json(); }
export const percent = (value: number | null | undefined, digits = 1) => value == null ? "—" : `${(value * 100).toFixed(digits)}%`;
