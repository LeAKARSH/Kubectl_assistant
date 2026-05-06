import React, { useState } from 'react';

export default function CommandOutput({ command }) {
  const [copied, setCopied] = useState(false);

  if (!command) return null;

  const lines = command.split('\n').filter(Boolean);

  const handleCopy = () => {
    navigator.clipboard.writeText(command).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  return (
    <div className="cmd-card">
      <div className="cmd-header">
        <div className="cmd-label">kubectl — bash</div>
        <div className="cmd-actions">
          <button
            className={`cmd-copy-btn${copied ? ' copied' : ''}`}
            onClick={handleCopy}
          >
            {copied ? '✓ Copied' : '⎘ Copy'}
          </button>
        </div>
      </div>
      <div className="cmd-body">
        {lines.map((line, i) => (
          <div key={i} className="cmd-line">
            <span className="cmd-prompt">$</span>
            <span className="cmd-text">{line}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

