import { StrictMode, useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { USE_MOCK } from "../shared/env";
import "../shared/base.css";
import { getKey, KEY_REJECTED, setKey } from "./api";
import "./console.css";
import { BenchView } from "./views/BenchView";
import { GraphView } from "./views/GraphView";
import { MapView } from "./views/MapView";
import { MemoryView } from "./views/MemoryView";
import { TraceView } from "./views/TraceView";

const NAV = [["trace", "Trace"], ["memory", "Memory"], ["graph", "Graph"], ["bench", "Benchmark"], ["map", "Live map"]] as const;

function useRoute() {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const on = () => setHash(location.hash);
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  const [name = "", arg = ""] = hash.replace(/^#\/?/, "").split("/");
  let id = arg;
  try { id = decodeURIComponent(arg); } catch { /* keep the raw text of a malformed link */ }
  return { name: name || "trace", id };
}

function App() {
  const { name, id } = useRoute();
  const [keyVersion, setKeyVersion] = useState(0);
  const keyInput = useRef<HTMLInputElement>(null);
  const main = useRef<HTMLElement>(null);
  // A link or form that navigated may have removed itself; do not leave focus nowhere.
  // Not on first load: that would start keyboard users past the navigation.
  const shown = useRef(`${name}/${id}`);
  useEffect(() => {
    if (shown.current === `${name}/${id}`) return;
    shown.current = `${name}/${id}`;
    if (document.activeElement === document.body) main.current?.focus();
  }, [name, id]);
  useEffect(() => {
    const ask = () => {
      if (!keyInput.current) return;
      keyInput.current.value = "";
      keyInput.current.focus();
    };
    addEventListener(KEY_REJECTED, ask);
    return () => removeEventListener(KEY_REJECTED, ask);
  }, []);
  const saveKey = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setKey(String(new FormData(e.currentTarget).get("key") ?? "").trim());
    setKeyVersion((v) => v + 1); // remount the view so it reads with the new key
  };
  return (
    <>
      {USE_MOCK && <p className="sample">SAMPLE DATA — invented rows for layout only. Not results.</p>}
      <div className="top">
        <strong>Déjà Vu console</strong>
        <nav aria-label="Views">
          {NAV.map(([path, label]) => (
            <a key={path} href={`#/${path}`} aria-current={name === path ? "page" : undefined}>{label}</a>
          ))}
        </nav>
        {!USE_MOCK && (
          <form onSubmit={saveKey} className="controls">
            <label>Console key <input ref={keyInput} name="key" type="password" autoComplete="off" defaultValue={getKey()} /></label>
            <button type="submit">Use key</button>
          </form>
        )}
      </div>
      <main key={keyVersion} ref={main} tabIndex={-1}>
        {name === "memory" ? <MemoryView />
          : name === "graph" ? <GraphView id={id} />
          : name === "bench" ? <BenchView />
          : name === "map" ? <MapView />
          : <TraceView key={id} id={id} />}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
