import type { Detection } from "@/lib/api";
import { colorFor } from "@/lib/draw";

interface Props {
  detections: Detection[];
  emptyText?: string;
}

export default function DetectionList({ detections, emptyText = "No detections yet." }: Props) {
  if (detections.length === 0) return <p className="muted">{emptyText}</p>;

  const counts = new Map<string, { id: number; n: number }>();
  for (const d of detections) {
    const entry = counts.get(d.label);
    if (entry) entry.n += 1;
    else counts.set(d.label, { id: d.class_id, n: 1 });
  }
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);

  return (
    <div>
      <div className="chips">
        {[...counts.entries()].map(([label, { id, n }]) => (
          <span key={label} className="chip">
            <i style={{ background: colorFor(id) }} />
            {label}
            <b>{n}</b>
          </span>
        ))}
      </div>
      <ul className="dets">
        {sorted.slice(0, 50).map((d, i) => (
          <li key={i}>
            <span className="name">
              <i style={{ background: colorFor(d.class_id) }} />
              {d.label}
            </span>
            <span className="bar">
              <span style={{ width: `${d.confidence * 100}%`, background: colorFor(d.class_id) }} />
            </span>
            <span className="num">{(d.confidence * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
      {sorted.length > 50 && <p className="muted">Showing the 50 most confident of {sorted.length}.</p>}
    </div>
  );
}
