import React, { useEffect, useMemo, useRef, useState } from 'react';
import { api } from './lib/api';
import { ChatMessage, ConversationSummary, DocumentSummary, ProviderChoice, RetrievalMode, SourceItem } from './types';

const EMPTY_TITLE = 'محادثة جديدة';

const formatDate = (value?: string) => {
  if (!value) return '';
  const date = new Date(value);
  return new Intl.DateTimeFormat('ar-EG', {
    dateStyle: 'medium',
    timeStyle: 'short'
  }).format(date);
};

const makeId = () => `${Date.now()}-${Math.random().toString(16).slice(2)}`;

const SourceCard = ({ source }: { source: SourceItem }) => {
  const label = source.source_type === 'web' ? 'ويب' : 'مستند';
  return (
    <div className="source-item">
      <div className="stack" style={{ gap: 6 }}>
        <div className="badge">{label}</div>
        <strong>{source.title || source.file_name || 'مصدر'}</strong>
        <span className="muted">
          {source.law_number ? `قانون ${source.law_number} ` : ''}
          {source.article_number ? `مادة ${source.article_number}` : ''}
          {source.court ? ` • ${source.court}` : ''}
          {source.page ? ` • صفحة ${source.page}` : ''}
        </span>
        {source.source_url ? (
          <a href={source.source_url} target="_blank" rel="noreferrer">
            فتح المصدر
          </a>
        ) : null}
        {source.excerpt ? <span>{source.excerpt}</span> : null}
      </div>
    </div>
  );
};

export default function App() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [composerValue, setComposerValue] = useState('');
  const [provider, setProvider] = useState<ProviderChoice>('auto');
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid');
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showUpload, setShowUpload] = useState(false);
  const [showSources, setShowSources] = useState(false);
  const [selectedSources, setSelectedSources] = useState<SourceItem[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [renameTarget, setRenameTarget] = useState<ConversationSummary | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const activeConversation = useMemo(
    () => conversations.find(item => item.conversation_id === activeConversationId) ?? null,
    [conversations, activeConversationId]
  );

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ block: 'end', behavior: 'smooth' });
  };

  const refreshConversations = async () => {
    try {
      const result = await api.listConversations();
      setConversations(result.conversations ?? []);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const refreshDocuments = async () => {
    try {
      const result = await api.listDocuments();
      setDocuments(result.documents ?? []);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const openConversation = async (conversationId: number) => {
    setActiveConversationId(conversationId);
    setError(null);
    try {
      const result = await api.getConversation(conversationId);
      const rawMessages = (result as any).messages ?? (result as any).history ?? [];
      const nextMessages: ChatMessage[] = rawMessages.map((message: any) => ({
        id: String(message.id ?? makeId()),
        role: message.role,
        content: message.content ?? message.prompt ?? message.answer ?? '',
        timestamp: message.timestamp ?? message.created_at,
        sources: message.sources ?? message.citations_json ?? []
      }));
      setMessages(nextMessages);
      setSelectedSources([]);
      setShowSources(false);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  useEffect(() => {
    void refreshConversations();
    void refreshDocuments();
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, isSending]);

  const startNewConversation = () => {
    setActiveConversationId(null);
    setMessages([]);
    setSelectedSources([]);
    setError(null);
    setComposerValue('');
  };

  const submitMessage = async () => {
    const message = composerValue.trim();
    if (!message || isSending) return;

    const userMessage: ChatMessage = {
      id: makeId(),
      role: 'user',
      content: message
    };
    const assistantId = makeId();

    setMessages(prev => [
      ...prev,
      userMessage,
      { id: assistantId, role: 'assistant', content: '', isStreaming: true }
    ]);
    setComposerValue('');
    setIsSending(true);
    setError(null);

    let nextConversationId = activeConversationId;

    try {
      await api.streamChat(
        {
          message,
          conversation_id: activeConversationId ?? undefined,
          retrieval_mode: retrievalMode,
          provider,
          document_ids: documents.map(doc => doc.document_id)
        },
        delta => {
          setMessages(prev =>
            prev.map(item =>
              item.id === assistantId
                ? { ...item, content: `${item.content}${delta}` }
                : item
            )
          );
        },
        payload => {
          nextConversationId = payload.conversation_id ?? nextConversationId;
          const sources = Array.isArray(payload.sources) ? payload.sources : [];
          setMessages(prev =>
            prev.map(item =>
              item.id === assistantId
                ? {
                    ...item,
                    isStreaming: false,
                    sources
                  }
                : item
            )
          );
          setSelectedSources(sources);
          setShowSources(Boolean(sources.length));
          if (nextConversationId !== null) {
            setActiveConversationId(nextConversationId);
          }
          void refreshConversations();
        },
        payload => {
          const detail = payload?.detail || 'Failed to generate a reply';
          setError(detail);
          setMessages(prev => prev.filter(item => item.id !== assistantId));
        }
      );
    } catch (err) {
      setError((err as Error).message);
      setMessages(prev => prev.filter(item => item.id !== assistantId));
    } finally {
      setIsSending(false);
      void refreshConversations();
    }
  };

  const uploadSelectedFiles = async () => {
    if (!selectedFiles.length || uploadBusy) return;
    setUploadBusy(true);
    setUploadMessage(null);
    try {
      const result = await api.uploadDocuments(selectedFiles);
      setUploadMessage(
        `تم رفع ${result.document_ids.length} ملف/ملفات${result.extraction_mode ? ` باستخدام ${result.extraction_mode}` : ''}.`
      );
      setSelectedFiles([]);
      setShowUpload(false);
      void refreshDocuments();
    } catch (err) {
      setUploadMessage((err as Error).message);
    } finally {
      setUploadBusy(false);
    }
  };

  const deleteDocument = async (documentId: number) => {
    await api.deleteDocument(documentId);
    void refreshDocuments();
  };

  const saveRename = async () => {
    if (!renameTarget) return;
    await api.renameConversation(renameTarget.conversation_id, renameValue.trim() || EMPTY_TITLE);
    setRenameTarget(null);
    setRenameValue('');
    void refreshConversations();
  };

  const deleteConversation = async (conversationId: number) => {
    await api.deleteConversation(conversationId);
    if (activeConversationId === conversationId) {
      startNewConversation();
    }
    void refreshConversations();
  };

  return (
    <div className="app-shell" dir="rtl">
      <aside className="sidebar">
        <div className="brand">
          <h1>المستشار القانوني المصري</h1>
          <p>
            واجهة محادثة عربية أولاً للبحث في المستندات القانونية والرجوع إلى المصادر الرسمية فقط.
          </p>
        </div>

        <button className="send-button" onClick={startNewConversation} type="button">
          محادثة جديدة
        </button>

        <div className="sidebar-section">
          <div className="section-title">
            <span>المحادثات</span>
            <span>{conversations.length}</span>
          </div>
          <div className="conversation-list">
            {conversations.map(item => (
              <div
                key={item.conversation_id}
                className={`conversation-item ${item.conversation_id === activeConversationId ? 'active' : ''}`}
              >
                <strong>{item.title || EMPTY_TITLE}</strong>
                <span>{formatDate(item.updated_at || item.created_at)}</span>
                <div className="controls" style={{ marginTop: 10 }}>
                  <button className="ghost-button" type="button" onClick={() => openConversation(item.conversation_id)}>
                    فتح
                  </button>
                  <button
                    className="ghost-button"
                    type="button"
                    onClick={() => {
                      setRenameTarget(item);
                      setRenameValue(item.title || EMPTY_TITLE);
                    }}
                  >
                    إعادة تسمية
                  </button>
                  <button className="ghost-button" type="button" onClick={() => deleteConversation(item.conversation_id)}>
                    حذف
                  </button>
                </div>
              </div>
            ))}
            {conversations.length === 0 ? (
              <div className="empty-state">لا توجد محادثات محفوظة بعد.</div>
            ) : null}
          </div>
        </div>

        <div className="sidebar-section">
          <div className="section-title">
            <span>المستندات</span>
            <span>{documents.length}</span>
          </div>
          <div className="document-list">
            {documents.map(doc => (
              <div key={doc.document_id} className="document-item">
                <strong>{doc.original_filename || doc.filename}</strong>
                <span>
                  {doc.page_count ? `${doc.page_count} صفحة` : 'بدون صفحات'}
                  {doc.chunk_count ? ` • ${doc.chunk_count} أجزاء` : ''}
                  {doc.extraction_mode ? ` • ${doc.extraction_mode}` : ''}
                </span>
                <div className="controls" style={{ marginTop: 10 }}>
                  <button className="ghost-button" type="button" onClick={() => deleteDocument(doc.document_id)}>
                    حذف
                  </button>
                </div>
              </div>
            ))}
            {documents.length === 0 ? (
              <div className="empty-state">ارفع ملفات قانونية لبدء بناء قاعدة المعرفة.</div>
            ) : null}
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <h2>{activeConversation?.title || EMPTY_TITLE}</h2>
            <p className="hint">
              {retrievalMode === 'hybrid'
                ? 'الوضع الهجين: المستندات المحلية ثم المصادر الرسمية على الويب.'
                : retrievalMode === 'documents'
                ? 'الوضع المحلي: يعتمد فقط على المستندات المرفوعة.'
                : 'الوضع الويب: يعتمد على المصادر الرسمية المسموح بها.'}
            </p>
          </div>
          <div className="toolbar">
            <button className="pill" type="button" onClick={() => setShowUpload(true)}>
              رفع مستندات
            </button>
            <button className="pill" type="button" onClick={() => setShowSources(prev => !prev)} disabled={!selectedSources.length}>
              المصادر
            </button>
          </div>
        </div>

        <section className="layout">
          <div className="chat-panel">
            <div className="messages">
              {messages.map(message => (
                <div key={message.id} className={`message-row ${message.role}`}>
                  <div className="message-bubble">
                    {message.content || (message.isStreaming ? '...' : '')}
                    {message.sources?.length ? (
                      <div className="bubble-meta">
                        <span className="badge">{message.sources.length} مصدر</span>
                      </div>
                    ) : null}
                  </div>
                </div>
              ))}
              <div ref={messagesEndRef} />
            </div>

            <div className="composer">
              <textarea
                placeholder="اكتب سؤالك القانوني بالعربية..."
                value={composerValue}
                onChange={e => setComposerValue(e.target.value)}
                onKeyDown={e => {
                  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                    e.preventDefault();
                    void submitMessage();
                  }
                }}
              />
              <div className="composer-actions">
                <div className="controls">
                  <select className="control" value={provider} onChange={e => setProvider(e.target.value as ProviderChoice)}>
                    <option value="auto">Auto</option>
                    <option value="mistral">Mistral</option>
                    <option value="gemini">Gemini</option>
                  </select>
                  <select className="control" value={retrievalMode} onChange={e => setRetrievalMode(e.target.value as RetrievalMode)}>
                    <option value="hybrid">Hybrid</option>
                    <option value="documents">Documents</option>
                    <option value="web">Web</option>
                  </select>
                </div>
                <button className="send-button" type="button" onClick={() => void submitMessage()} disabled={isSending}>
                  {isSending ? 'جارٍ الإرسال...' : 'إرسال'}
                </button>
              </div>
              <div className="bubble-meta" style={{ marginTop: 10 }}>
                <span>Ctrl + Enter للإرسال</span>
                {error ? <span style={{ color: 'var(--danger)' }}>{error}</span> : null}
                {uploadMessage ? <span>{uploadMessage}</span> : null}
              </div>
            </div>
          </div>

          <aside className="panel source-panel">
            <div className="panel-header">
              <h3>المصادر</h3>
              <span className="muted">{selectedSources.length}</span>
            </div>
            {showSources && selectedSources.length ? (
              <div className="source-list">
                {selectedSources.map((source, index) => (
                  <SourceCard key={`${source.title || source.file_name || 'source'}-${index}`} source={source} />
                ))}
              </div>
            ) : (
              <div className="empty-state">
                ستظهر هنا المصادر التي استُخدمت في آخر إجابة، مع اسم المستند أو الرابط ورقم الصفحة أو المادة.
              </div>
            )}
          </aside>
        </section>
      </main>

      {showUpload ? (
        <div className="drawer" role="dialog" aria-modal="true">
          <div className="drawer-card">
            <div className="panel-header">
              <h3>رفع مستندات</h3>
              <button className="icon-button" type="button" onClick={() => setShowUpload(false)}>
                ×
              </button>
            </div>
            <div className="dropzone">
              <input
                type="file"
                multiple
                accept=".pdf,.docx,.txt,.png,.jpg,.jpeg"
                onChange={e => setSelectedFiles(Array.from(e.target.files ?? []))}
              />
              <div className="stack" style={{ marginTop: 12 }}>
                {selectedFiles.map(file => (
                  <div key={`${file.name}-${file.size}`} className="document-item">
                    <strong>{file.name}</strong>
                    <span>{Math.round(file.size / 1024)} KB</span>
                  </div>
                ))}
                {selectedFiles.length === 0 ? (
                  <div className="empty-state">اختر ملفات PDF أو صور أو Word أو نص.</div>
                ) : null}
              </div>
            </div>
            <div className="composer-actions">
              <span className="muted">سيتم الفهرسة تلقائياً بعد الرفع.</span>
              <button className="send-button" type="button" disabled={!selectedFiles.length || uploadBusy} onClick={() => void uploadSelectedFiles()}>
                {uploadBusy ? 'جارٍ الرفع...' : 'رفع'}
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {renameTarget ? (
        <div className="drawer" role="dialog" aria-modal="true">
          <div className="modal-card">
            <div className="panel-header">
              <h3>إعادة تسمية المحادثة</h3>
              <button className="icon-button" type="button" onClick={() => setRenameTarget(null)}>
                ×
              </button>
            </div>
            <div className="form-grid">
              <input className="control" value={renameValue} onChange={e => setRenameValue(e.target.value)} />
              <div className="composer-actions">
                <button className="ghost-button" type="button" onClick={() => setRenameTarget(null)}>
                  إلغاء
                </button>
                <button className="send-button" type="button" onClick={() => void saveRename()}>
                  حفظ
                </button>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
