// Crisp 8x8 renderer made of SVG rects. "model" = what the network receives
// (light strokes on dark); "print" = the same data as ink on paper.
export function PixelGrid({
  pixels, variant = "model", className = "", title,
}: { pixels: ArrayLike<number>; variant?: "model" | "print"; className?: string; title?: string }) {
  const dark = variant === "model";
  const rects = [];
  for (let i = 0; i < 64; i++) {
    const v = pixels[i];
    if (v <= 0.004) continue;
    rects.push(
      <rect key={i} x={i % 8} y={Math.floor(i / 8)} width={1} height={1}
        fill={dark ? "#f4f1ea" : "#16161a"} fillOpacity={Math.min(1, v)} />,
    );
  }
  return (
    <svg viewBox="0 0 8 8" shapeRendering="crispEdges" role="img" aria-label={title ?? "8 by 8 pixel image"}
      className={className} preserveAspectRatio="xMidYMid meet">
      <rect width="8" height="8" fill={dark ? "#16161a" : "#faf8f3"} />
      {rects}
    </svg>
  );
}
