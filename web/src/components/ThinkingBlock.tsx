import React, { useState } from "react";

interface ThinkingBlockProps {
  reasoning: string;
}

export const ThinkingBlock: React.FC<ThinkingBlockProps> = ({ reasoning }) => {
  const [open, setOpen] = useState(false);

  if (!reasoning.trim()) return null;

  return (
    <div className="thinking-box">
      <button type="button" className="thinking-toggle" onClick={() => setOpen((v) => !v)}>
        <span className={`tool-chevron ${open ? "open" : ""}`} aria-hidden="true">
          ▸
        </span>
        <span>思考过程 · {reasoning.length} 字</span>
      </button>
      {open && <div className="thinking-content">{reasoning}</div>}
    </div>
  );
};
