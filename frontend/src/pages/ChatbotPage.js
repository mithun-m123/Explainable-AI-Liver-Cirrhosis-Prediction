import React, { useEffect, useRef, useState } from 'react';
import '../styles/pages/ChatbotPage.css';
import { chatbotAPI } from '../api';

/* ── Suggested questions specific to this LiverAI project ─────────────── */
const SUGGESTIONS = [
  'What is liver cirrhosis?',
  'What do the 4 stages mean?',
  'What is the FIB-4 index?',
  'How does the AI model work?',
  'What is SHAP explainability?',
  'What does high bilirubin indicate?',
  'What is Hepatomegaly?',
  'How accurate is the prediction?',
  'What is APRI score?',
  'When should I see a doctor?',
];

/* ── Avatar initials ─────────────────────────────────────────────────── */
const BotAvatar = () => (
  <div className="avatar bot-avatar" aria-hidden="true">🫀</div>
);
const UserAvatar = () => (
  <div className="avatar user-avatar" aria-hidden="true">👤</div>
);

const ChatbotPage = () => {
  const [sessionId,  setSessionId]  = useState(null);
  const [messages,   setMessages]   = useState([]);
  const [input,      setInput]      = useState('');
  const [loading,    setLoading]    = useState(true);
  const [sending,    setSending]    = useState(false);
  const [error,      setError]      = useState('');
  const bottomRef  = useRef(null);
  const inputRef   = useRef(null);

  /* ── Init ── */
  useEffect(() => {
    const init = async () => {
      try {
        const token = localStorage.getItem('auth_token');
        if (!token) {
          setError('Please log in to use the LiverAI assistant.');
          setLoading(false);
          return;
        }
        const res = await chatbotAPI.start();
        setSessionId(res.session_id || res.id || 'local');
        setMessages([{
          type: 'bot',
          content: res.message ||
            "Hello! I'm the LiverAI assistant. I can answer questions about liver cirrhosis, symptoms, lab values, the AI prediction models, SHAP explainability, and how to use this platform. What would you like to know?",
          ts: new Date(),
        }]);
      } catch (e) {
        // If backend init fails, start local-only mode
        setSessionId('local');
        setMessages([{
          type: 'bot',
          content: "Hello! I'm the LiverAI assistant. Ask me anything about liver cirrhosis, symptoms, lab results, or how this AI platform works.",
          ts: new Date(),
        }]);
      } finally {
        setLoading(false);
      }
    };
    init();
  }, []);

  /* ── Auto-scroll ── */
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  /* ── Send ── */
  const send = async (text) => {
    const msg = (text || input).trim();
    if (!msg || sending) return;
    setInput('');
    setError('');
    setMessages(prev => [...prev, { type: 'user', content: msg, ts: new Date() }]);
    setSending(true);
    try {
      const res = await chatbotAPI.send(sessionId, msg);
      setMessages(prev => [...prev, {
        type: 'bot',
        content: res.message || res.response || 'Sorry, I could not process that.',
        ts: new Date(),
      }]);
    } catch (e) {
      setMessages(prev => [...prev, {
        type: 'bot',
        content: 'Sorry, I had trouble responding. Please try again.',
        ts: new Date(),
        isError: true,
      }]);
    } finally {
      setSending(false);
      inputRef.current?.focus();
    }
  };

  const handleKey = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } };

  const fmt = (d) => d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  /* ── Render ── */
  return (
    <div className="chatbot-page">
      {/* Header */}
      <div className="chatbot-header">
        <div className="chatbot-header-left">
          <div className="chatbot-logo">🫀</div>
          <div>
            <h1>LiverAI Assistant</h1>
            <p>Specialist in liver cirrhosis, lab values &amp; AI explainability</p>
          </div>
        </div>
        <div className="chatbot-status">
          <span className="status-dot active" />
          Online
        </div>
      </div>

      <div className="chatbot-body">
        {/* Sidebar — suggested questions */}
        <div className="chatbot-suggestions">
          <div className="suggestions-title">Suggested Questions</div>
          {SUGGESTIONS.map((q, i) => (
            <button key={i} className="suggestion-chip" onClick={() => send(q)} disabled={sending}>
              {q}
            </button>
          ))}
        </div>

        {/* Main chat area */}
        <div className="chatbot-main">
          <div className="chat-window">
            {loading ? (
              <div className="chat-loading">
                <div className="typing-dot" /><div className="typing-dot" /><div className="typing-dot" />
              </div>
            ) : error ? (
              <div className="chat-error-banner">{error}</div>
            ) : (
              <>
                {messages.map((m, i) => (
                  <div key={i} className={`chat-row ${m.type}`}>
                    {m.type === 'bot' && <BotAvatar />}
                    <div className={`chat-bubble ${m.type} ${m.isError ? 'bubble-error' : ''}`}>
                      <div className="bubble-text">{m.content}</div>
                      <div className="bubble-ts">{fmt(m.ts)}</div>
                    </div>
                    {m.type === 'user' && <UserAvatar />}
                  </div>
                ))}

                {/* Typing indicator */}
                {sending && (
                  <div className="chat-row bot">
                    <BotAvatar />
                    <div className="chat-bubble bot typing-bubble">
                      <div className="typing-dot" />
                      <div className="typing-dot" />
                      <div className="typing-dot" />
                    </div>
                  </div>
                )}
                <div ref={bottomRef} />
              </>
            )}
          </div>

          {/* Input */}
          <div className="chat-input-bar">
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={handleKey}
              placeholder="Ask about liver cirrhosis, lab values, AI models…"
              disabled={loading || sending}
              className="chat-input"
            />
            <button
              className="btn-send"
              onClick={() => send()}
              disabled={!input.trim() || loading || sending}
              aria-label="Send">
              ➤
            </button>
          </div>

          <p className="chat-disclaimer">
            LiverAI provides educational information only. Always consult a qualified healthcare professional for medical advice.
          </p>
        </div>
      </div>
    </div>
  );
};

export default ChatbotPage;
