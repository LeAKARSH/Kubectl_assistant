import React from 'react';

export default function Header({ status }) {
  const modelLoaded = status?.model_loaded;
  const ragEnabled  = status?.rag_enabled && status?.rag_available;
  const chunks      = status?.rag_chunks ?? 0;

  return (
    <header className="header app-header">
      <div className="header-brand">
        <div className="header-logo">⎈</div>
        <div>
          <div className="header-title">Kubectl Complete</div>
          <div className="header-sub">Kubernetes Copilot · RAG + Chain-of-Thought</div>
        </div>
      </div>

      <div className="header-badges">
        <span className={`badge ${modelLoaded ? 'badge-model' : 'badge-rag-off'}`}>
          <span className={`badge-dot ${modelLoaded ? 'badge-dot-purple' : 'badge-dot-red'}`} />
          {modelLoaded ? 'Model Loaded' : 'Model Unavailable'}
        </span>

        <span className={`badge ${ragEnabled ? 'badge-rag-on' : 'badge-rag-off'}`}>
          <span className={`badge-dot ${ragEnabled ? 'badge-dot-green' : 'badge-dot-red'}`} />
          RAG {ragEnabled ? 'On' : 'Off'}
        </span>

        {chunks > 0 && (
          <span className="badge badge-chunks">
            ⎇ {chunks.toLocaleString()} chunks
          </span>
        )}
      </div>
    </header>
  );
}
