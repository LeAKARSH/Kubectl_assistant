import React from 'react';

export default function DebugPanel({ slots, reasoning }) {
  if (!slots && !reasoning) return null;

  return (
    <details className="debug-panel">
      <summary className="debug-summary">
        🔬 Debug Info
      </summary>
      <div className="debug-body">
        {reasoning && (
          <div>
            <div className="debug-section-title">🧠 Chain-of-Thought Reasoning</div>
            <pre className="debug-pre">{reasoning}</pre>
          </div>
        )}
        {slots && (
          <div>
            <div className="debug-section-title">🎯 Extracted Slots</div>
            <pre className="debug-pre">{JSON.stringify(slots, null, 2)}</pre>
          </div>
        )}
      </div>
    </details>
  );
}
