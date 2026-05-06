import React, { useRef, useState } from 'react';
import { api } from '../api.js';

const QUICK_PROMPTS = [
  'List all pods in dev namespace',
  'Get logs from deployment api in prod',
  'Create configmap app-config with mode=production',
  'Scale deployment web to 3 replicas in prod',
  'Expose deployment my-app on port 80 as ClusterIP',
  'Restart deployment backend in staging',
];

export default function Sidebar({
  ragEnabled, debugMode, onRagToggle, onDebugToggle,
  onRebuild, onTrain, onQuickPrompt, statusMsg,
}) {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [ingesting, setIngesting] = useState(false);
  const [ingestMsg, setIngestMsg] = useState('');
  const [rebuilding, setRebuilding] = useState(false);
  const [training, setTraining] = useState(false);

  const handleFileChange = (e) => {
    const f = e.target.files[0];
    if (f) setSelectedFile(f);
  };

  const handleIngest = async () => {
    if (!selectedFile) return;
    setIngesting(true);
    setIngestMsg('Starting ingestion…');
    try {
      const fd = new FormData();
      fd.append('file', selectedFile);
      await api.ingest(fd);
      // Poll status
      const poll = setInterval(async () => {
        const s = await api.ingestStatus();
        setIngestMsg(s.message);
        if (s.complete) {
          clearInterval(poll);
          setIngesting(false);
        }
      }, 1500);
    } catch (err) {
      setIngestMsg(`Error: ${err.message}`);
      setIngesting(false);
    }
  };

  const handleRebuild = async () => {
    setRebuilding(true);
    try { await onRebuild(); } finally { setRebuilding(false); }
  };

  const handleTrain = async () => {
    setTraining(true);
    try { await onTrain(); } finally { setTraining(false); }
  };

  return (
    <aside className="sidebar app-sidebar">

      {/* Controls */}
      <div className="sidebar-section">
        <div className="sidebar-section-title">⚙ Controls</div>

        <div className="toggle-row">
          <span className="toggle-label">RAG Retrieval</span>
          <label className="toggle-switch">
            <input type="checkbox" checked={ragEnabled} onChange={e => onRagToggle(e.target.checked)} />
            <span className="toggle-slider" />
          </label>
        </div>

        <div className="toggle-row">
          <span className="toggle-label">Debug Mode</span>
          <label className="toggle-switch">
            <input type="checkbox" checked={debugMode} onChange={e => onDebugToggle(e.target.checked)} />
            <span className="toggle-slider" />
          </label>
        </div>

        <button className="btn btn-secondary" onClick={handleRebuild} disabled={rebuilding}>
          {rebuilding ? <span className="spin">↻</span> : '↻'} Rebuild RAG Index
        </button>

        <button className="btn btn-danger" onClick={handleTrain} disabled={training}>
          {training ? <span className="spin">◌</span> : '🎯'} Train LoRA (DPO)
        </button>

        {statusMsg && (
          <div className="ingest-status" style={{ marginTop: 8 }}>
            {statusMsg}
          </div>
        )}
      </div>

      {/* Document ingestion */}
      <div className="sidebar-section">
        <div className="sidebar-section-title">📄 Document Ingest</div>

        <div className="upload-zone" onClick={() => fileInputRef.current?.click()}>
          <span className="upload-icon">📁</span>
          <div className="upload-text">Click to select file</div>
          <div className="upload-text" style={{ fontSize: 10, marginTop: 2 }}>
            PDF · DOCX · PNG · JPG
          </div>
          {selectedFile && (
            <div className="upload-file-name">{selectedFile.name}</div>
          )}
        </div>
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx,.doc,.png,.jpg,.jpeg"
          style={{ display: 'none' }}
          onChange={handleFileChange}
        />

        <button
          className="btn btn-secondary"
          onClick={handleIngest}
          disabled={!selectedFile || ingesting}
          style={{ marginBottom: 0 }}
        >
          {ingesting ? <span className="spin">⟳</span> : '⬆'} Ingest File
        </button>

        {ingestMsg && <div className="ingest-status">{ingestMsg}</div>}
      </div>

      {/* Quick prompts */}
      <div className="sidebar-section">
        <div className="sidebar-section-title">⚡ Quick Prompts</div>
        {QUICK_PROMPTS.map((p) => (
          <button key={p} className="quick-prompt" onClick={() => onQuickPrompt(p)}>
            {p}
          </button>
        ))}
      </div>

    </aside>
  );
}
