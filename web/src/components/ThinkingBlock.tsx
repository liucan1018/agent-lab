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
        <span>思考过程（{reasoning.length} 字符）</span>
        <span>{open ? "收起" : "展开"}</span>
      </button>
      {open && <div className="thinking-content">{reasoning}</div>}
    </div>
  );
};
