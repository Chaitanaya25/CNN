"use client";
import { useCallback, useEffect, useRef, useState } from "react";

const SIZE = 280;
const PAPER = "#fbfaf6";
const INK = "#16161a";
type Stroke = { x: number; y: number }[];

/** 280x280 drawing surface. Calls onChange with a snapshot canvas, or null when empty. */
export function DrawPad({ onChange }: { onChange: (c: HTMLCanvasElement | null) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const strokes = useRef<Stroke[]>([]);
  const current = useRef<Stroke | null>(null);
  const [count, setCount] = useState(0);

  const paint = useCallback(() => {
    const c = ref.current;
    if (!c) return;
    const g = c.getContext("2d")!;
    g.fillStyle = PAPER;
    g.fillRect(0, 0, SIZE, SIZE);
    g.strokeStyle = INK;
    g.fillStyle = INK;
    g.lineWidth = 22;
    g.lineCap = "round";
    g.lineJoin = "round";
    for (const s of strokes.current) {
      if (s.length === 1) {
        g.beginPath(); g.arc(s[0].x, s[0].y, 11, 0, Math.PI * 2); g.fill();
        continue;
      }
      g.beginPath();
      g.moveTo(s[0].x, s[0].y);
      for (let i = 1; i < s.length; i++) g.lineTo(s[i].x, s[i].y);
      g.stroke();
    }
  }, []);

  useEffect(() => { paint(); }, [paint]);

  const emit = useCallback(() => {
    setCount(strokes.current.length);
    if (strokes.current.length === 0) { onChange(null); return; }
    const snap = document.createElement("canvas");
    snap.width = SIZE; snap.height = SIZE;
    snap.getContext("2d")!.drawImage(ref.current!, 0, 0);
    onChange(snap);
  }, [onChange]);

  const pt = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: ((e.clientX - r.left) * SIZE) / r.width, y: ((e.clientY - r.top) * SIZE) / r.height };
  };

  function down(e: React.PointerEvent) {
    e.preventDefault();
    ref.current!.setPointerCapture(e.pointerId);
    current.current = [pt(e)];
    strokes.current.push(current.current);
    paint();
  }
  function move(e: React.PointerEvent) {
    if (!current.current) return;
    current.current.push(pt(e));
    paint();
  }
  function up() {
    if (!current.current) return;
    current.current = null;
    emit();
  }

  return (
    <div>
      <canvas
        ref={ref}
        width={SIZE}
        height={SIZE}
        aria-label="Drawing area. Draw one digit with a mouse, finger or stylus."
        className="block aspect-square w-full max-w-[280px] cursor-crosshair border border-rule-strong bg-card"
        style={{ touchAction: "none" }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
      />
      <div className="mt-2 flex gap-2">
        <button type="button" className="btn" disabled={count === 0}
          onClick={() => { strokes.current.pop(); paint(); emit(); }}>Undo</button>
        <button type="button" className="btn" disabled={count === 0}
          onClick={() => { strokes.current = []; paint(); emit(); }}>Clear</button>
      </div>
      <p className="mt-2 text-sm text-mute">Draw one digit, thick and centered. It reads when you lift the pen.</p>
    </div>
  );
}
