"use client";
import { useCallback, useLayoutEffect, useRef, useState } from "react";

export interface TabDef { id: string; label: string }

export function Tabs({
  tabs, value, onChange, label, idPrefix,
}: { tabs: TabDef[]; value: string; onChange: (id: string) => void; label: string; idPrefix: string }) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [bar, setBar] = useState({ left: 0, width: 0 });

  const measure = useCallback(() => {
    const el = refs.current[value];
    if (el) setBar({ left: el.offsetLeft, width: el.offsetWidth });
  }, [value]);

  useLayoutEffect(() => {
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [measure]);

  function onKey(e: React.KeyboardEvent, i: number) {
    let n = -1;
    if (e.key === "ArrowRight") n = (i + 1) % tabs.length;
    else if (e.key === "ArrowLeft") n = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = tabs.length - 1;
    if (n >= 0) {
      e.preventDefault();
      onChange(tabs[n].id);
      refs.current[tabs[n].id]?.focus();
    }
  }

  return (
    <div role="tablist" aria-label={label} className="relative grid grid-cols-3 border-b border-rule sm:flex">
      {tabs.map((t, i) => (
        <button
          key={t.id}
          ref={(el) => { refs.current[t.id] = el; }}
          role="tab"
          id={`${idPrefix}-tab-${t.id}`}
          aria-selected={value === t.id}
          aria-controls={`${idPrefix}-panel-${t.id}`}
          tabIndex={value === t.id ? 0 : -1}
          onClick={() => onChange(t.id)}
          onKeyDown={(e) => onKey(e, i)}
          className={`min-h-11 px-4 py-2.5 text-center text-sm font-medium transition-colors sm:text-left sm:first:pl-0 ${value === t.id ? "text-ink" : "text-mute hover:text-ink"}`}
        >
          {t.label}
        </button>
      ))}
      <span
        aria-hidden
        className="absolute -bottom-px h-0.5 bg-accent transition-[left,width] duration-200 ease-out"
        style={{ left: bar.left, width: bar.width }}
      />
    </div>
  );
}
