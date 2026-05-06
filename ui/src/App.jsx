import React, { useState, useEffect, useRef } from 'react';
import Header from './components/Header.jsx';
import Sidebar from './components/Sidebar.jsx';
import CommandOutput from './components/CommandOutput.jsx';
import DebugPanel from './components/DebugPanel.jsx';
import { api } from './api.js';

function FeedbackBar({ prompt, command }) {
  const [submitted, setSubmitted] = useState(false);
  const [showCorrection, setShowCorrection] = useState(false);
  const [correction, setCorrection] = useState('');

  if (submitted) {
    return (
      <div className="feedback-bar">
        <span className="status-ok">✓ Feedback submitted</span>
      </div>
    );
  }

  const handleFeedback = async (isUp) => {
    if (isUp) {
      try {
        await api.feedback(prompt, command, null);
      } catch (err) {
        console.error(err);
      }
      setSubmitted(true);
    } else {
      setShowCorrection(true);
    }
  };

  const handleCorrection = async () => {
    if (!correction.trim()) return;
    try {
      await api.feedback(prompt, command, correction);
    } catch (err) {
      console.error(err);
    }
    setSubmitted(true);
  };

  return (
    <div className="feedback-bar">
      <span className="feedback-label">Was this command helpful?</span>
      <button className="feedback-btn feedback-btn-up" onClick={() => handleFeedback(true)}>👍 Yes</button>
      <button className="feedback-btn feedback-btn-down" onClick={() => handleFeedback(false)}>👎 No</button>
      {showCorrection && (
        <div className="correction-row">
          <input 
            className="correction-input" 
            placeholder="Provide correct command..." 
            value={correction}
            onChange={e => setCorrection(e.target.value)}
          />
          <button className="correction-submit" onClick={handleCorrection}>Submit Correction</button>
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [status, setStatus] = useState({});
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [debugMode, setDebugMode] = useState(false);
  const [ragEnabled, setRagEnabled] = useState(true);
  const [statusMsg, setStatusMsg] = useState('');
  const chatRef = useRef(null);

  const fetchStatus = async () => {
    try {
      const s = await api.status();
      setStatus(s);
      if (s.rag_enabled !== undefined) {
        setRagEnabled(s.rag_enabled);
      }
    } catch (err) {
      console.error('Failed to fetch status:', err);
    }
  };

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(fetchStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (chatRef.current) {
      chatRef.current.scrollTop = chatRef.current.scrollHeight;
    }
  }, [messages, loading]);

  const handleGenerate = async (e) => {
    if (e) e.preventDefault();
    const query = input.trim();
    if (!query || loading) return;

    const userMsg = { role: 'user', content: query };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const res = await api.generate(query, debugMode);
      setMessages(prev => [...prev, {
        role: 'ai',
        content: res.message || (res.command ? '' : 'No response generated.'),
        command: res.command,
        slots: res.slots,
        reasoning: res.reasoning,
        path: res.path,
        responseKind: res.response_kind,
        prompt: query
      }]);
    } catch (err) {
      setMessages(prev => [...prev, {
        role: 'ai',
        content: `Error: ${err.message}`
      }]);
    } finally {
      setLoading(false);
      fetchStatus();
    }
  };

  const handleRagToggle = async (enabled) => {
    try {
      await api.ragToggle(enabled);
      setRagEnabled(enabled);
      fetchStatus();
    } catch (err) {
      console.error(err);
    }
  };

  const handleRebuild = async () => {
    setStatusMsg('Rebuilding index...');
    try {
      await api.ragRebuild();
      setStatusMsg('Rebuild complete.');
      fetchStatus();
    } catch (err) {
      setStatusMsg(`Rebuild error: ${err.message}`);
    }
    setTimeout(() => setStatusMsg(''), 3000);
  };

  const handleTrain = async () => {
    setStatusMsg('Training LoRA...');
    try {
      await api.train();
      setStatusMsg('Training complete.');
      fetchStatus();
    } catch (err) {
      setStatusMsg(`Train error: ${err.message}`);
    }
    setTimeout(() => setStatusMsg(''), 3000);
  };

  const handleQuickPrompt = (p) => {
    setInput(p);
  };

  return (
    <div className="app-shell">
      <Header status={status} />
      <Sidebar 
        ragEnabled={ragEnabled}
        debugMode={debugMode}
        onRagToggle={handleRagToggle}
        onDebugToggle={setDebugMode}
        onRebuild={handleRebuild}
        onTrain={handleTrain}
        onQuickPrompt={handleQuickPrompt}
        statusMsg={statusMsg}
      />
      <main className="app-main">
        <div className="chat-panel" ref={chatRef}>
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">⎈</div>
              <div className="empty-title">How can I help?</div>
              <div className="empty-sub">
                Ask me to create deployments, scale pods, expose services, or query the cluster state in natural language.
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <div key={idx} className={`message ${msg.role === 'user' ? 'message-user' : ''}`}>
                <div className={`msg-avatar ${msg.role === 'user' ? 'msg-avatar-user' : 'msg-avatar-ai'}`}>
                  {msg.role === 'user' ? 'U' : '⎈'}
                </div>
                <div className="msg-body">
                  {(msg.content || !msg.command) && (
                    <div className={`msg-bubble ${msg.role === 'user' ? 'msg-bubble-user' : 'msg-bubble-ai'} ${msg.responseKind === 'clarify' ? 'msg-clarify' : ''}`}>
                      {msg.content}
                    </div>
                  )}
                  {msg.role === 'ai' && msg.responseKind === 'command' && msg.command && (
                    <CommandOutput command={msg.command} />
                  )}
                  {msg.role === 'ai' && debugMode && (msg.slots || msg.reasoning) && (
                    <DebugPanel slots={msg.slots} reasoning={msg.reasoning} />
                  )}
                  {msg.role === 'ai' && msg.responseKind === 'command' && msg.command && (
                    <FeedbackBar prompt={msg.prompt} command={msg.command} />
                  )}
                </div>
              </div>
            ))
          )}
          {loading && (
            <div className="typing-indicator">
              <div className="typing-dot" />
              <div className="typing-dot" />
              <div className="typing-dot" />
            </div>
          )}
        </div>
        
        <div className="input-area">
          <form className="input-row" onSubmit={handleGenerate}>
            <textarea 
              className="input-box" 
              placeholder="E.g., List all pods in dev namespace..."
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleGenerate();
                }
              }}
            />
            <button type="submit" className="send-btn" disabled={!input.trim() || loading}>
              ↗
            </button>
          </form>
          <div className="input-hint">
            AI-generated commands may not always be perfectly accurate. Please verify commands before executing them in production.
          </div>
        </div>
      </main>
    </div>
  );
}

