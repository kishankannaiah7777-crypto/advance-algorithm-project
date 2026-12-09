"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { getJSON, Health } from "@/lib/api";
import { usePathname } from "next/navigation";
import { Activity, ChartNoAxesCombined, Clock3, Info, Leaf, PanelLeftClose, PanelLeftOpen, ScanSearch } from "lucide-react";
import { cn } from "@/lib/utils";
const nav = [{ href: "/", label: "Overview", icon: Activity }, { href: "/analyze", label: "Crop analysis", icon: ScanSearch }, { href: "/history", label: "History", icon: Clock3 }, { href: "/performance", label: "Performance", icon: ChartNoAxesCombined }, { href: "/about", label: "About", icon: Info }];
export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const toggleLabel = sidebarOpen ? "Close sidebar" : "Open sidebar";
  const ToggleIcon = sidebarOpen ? PanelLeftClose : PanelLeftOpen;

  return <div className="min-h-screen bg-[#f8f9f5] text-stone-900">
    <aside id="workspace-sidebar" className={cn(
      "fixed inset-y-0 left-0 z-30 hidden flex-col overflow-y-auto border-r border-stone-200 bg-[#eaf0e6] py-7 lg:flex",
      sidebarOpen ? "w-64 px-5" : "w-16 px-2",
    )}>
      <div className="flex items-center justify-between">
        {sidebarOpen && (
          <Link href="/" className="flex items-center gap-3">
            <span className="grid h-11 w-11 place-items-center rounded-2xl bg-emerald-900 text-white"><Leaf size={23}/></span>
            <span><strong className="block text-xl tracking-tight">Fieldwise</strong>
              <small className="text-xs uppercase tracking-widest text-emerald-800">Agricultural AI</small>
            </span>
          </Link>
        )}
        <button type="button" aria-controls="workspace-sidebar" aria-expanded={sidebarOpen}
          aria-label={toggleLabel} title={toggleLabel} onClick={() => setSidebarOpen(open => !open)}
          className={cn("grid h-11 w-11 shrink-0 place-items-center rounded-xl border border-stone-300 bg-white text-emerald-950 hover:bg-emerald-50 focus-visible:outline-emerald-700", !sidebarOpen && "mx-auto")}>
          <ToggleIcon size={18} aria-hidden="true"/>
        </button>
      </div>
      {sidebarOpen && <div className="mt-12 px-3 text-[11px] font-semibold uppercase tracking-[.2em] text-stone-500">Workspace</div>}
      <nav aria-label="Workspace" className="mt-4 space-y-1">
        {nav.map(({ href, label, icon: Icon }) => (
          <Link key={href} href={href} aria-current={pathname === href ? "page" : undefined}
            title={sidebarOpen ? undefined : label}
            className={cn("flex min-h-11 items-center rounded-xl text-sm font-medium text-stone-600 hover:bg-white focus-visible:outline-emerald-700",
              sidebarOpen ? "gap-3 px-3" : "justify-center",
              pathname === href && "bg-[#184735] font-semibold text-white shadow-sm hover:bg-[#20533f]")}>
            <Icon size={19} aria-hidden="true"/><span className={sidebarOpen ? undefined : "sr-only"}>{label}</span>
          </Link>
        ))}
      </nav>
      <div className={cn("mt-auto rounded-2xl border border-emerald-200 bg-emerald-50 p-4", !sidebarOpen && "hidden")}>
        <div className="text-xs font-bold uppercase tracking-widest text-emerald-800">Model status</div>
        <ModelStatus/>
      </div>
    </aside>
    <div className={sidebarOpen ? "lg:pl-64" : "lg:pl-16"}><header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-stone-200 bg-[#f8f9f5]/95 px-5 backdrop-blur lg:hidden"><Link href="/" className="flex items-center gap-2 font-bold"><Leaf className="text-emerald-800"/>Fieldwise</Link><span className="rounded-full bg-emerald-100 px-3 py-1 text-xs font-bold text-emerald-900">AGRICULTURAL AI</span></header><main className="mx-auto max-w-7xl px-5 pb-28 pt-8 sm:px-8 lg:px-10 lg:pb-12 lg:pt-10">{children}</main></div><nav className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-stone-200 bg-white px-2 pb-[env(safe-area-inset-bottom)] lg:hidden">{nav.map(({href,label,icon:Icon})=><Link key={href} href={href} aria-current={pathname===href ? "page" : undefined} className={cn("flex flex-col items-center gap-1 py-3 text-[10px] font-medium text-stone-500",pathname===href&&"text-emerald-800")}><Icon size={19}/><span>{label=== "Crop analysis" ? "Analyze" : label}</span></Link>)}</nav></div>; }

function ModelStatus() { const [health,setHealth]=useState<Health|null>(null); const [error,setError]=useState(false); useEffect(()=>{getJSON<Health>("/health").then(setHealth).catch(()=>setError(true))},[]); return <p className="mt-2 text-sm leading-relaxed text-emerald-950">{error ? "API unavailable; start the backend." : health?.mode==="model" ? health.model_ready ? "Calibrated model is ready for crop analysis." : "Model artifacts are unavailable; check the API status." : health?.mode==="mock" ? "Demo mode is active. Results are illustrative." : "Checking model availabilityâ€¦"}</p>; }
