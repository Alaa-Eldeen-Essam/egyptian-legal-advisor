import {
  ConversationSummary,
  DocumentSummary,
  DocumentUploadResult,
  LegalBranchChoice
} from '../types';

export interface ApiError extends Error {
  status?: number;
  detail?: string;
  payload?: unknown;
}

const normalizeBaseUrl = (baseUrl?: string) => {
  if (!baseUrl) return '';
  return baseUrl.replace(/\/$/, '');
};

const buildUrl = (path: string, baseUrl?: string) => {
  if (/^https?:\/\//i.test(path)) return path;
  const base = normalizeBaseUrl(baseUrl ?? import.meta.env.VITE_API_BASE_URL ?? '');
  return `${base}${path}`;
};

const normalizeConversation = (item: any): ConversationSummary => ({
  conversation_id: Number(item.conversation_id ?? item.id ?? 0),
  title: String(item.title ?? item.conversation_title ?? item.name ?? ''),
  created_at: item.created_at ?? item.conversation_created_at ?? undefined,
  updated_at: item.updated_at ?? item.conversation_updated_at ?? undefined
});

const normalizeDocument = (item: any): DocumentSummary => ({
  document_id: Number(item.document_id ?? item.id ?? 0),
  filename: String(item.filename ?? item.file_name ?? item.name ?? ''),
  original_filename: item.original_filename ?? item.originalName ?? item.display_name ?? undefined,
  title: item.title ?? undefined,
  page_count: item.page_count ?? item.pages ?? undefined,
  chunk_count: item.chunk_count ?? item.chunks ?? undefined,
  extraction_mode: item.extraction_mode ?? item.mode ?? undefined,
  created_at: item.created_at ?? undefined,
  legal_branch: item.legal_branch ?? undefined
});

export const readJson = async <T>(
  path: string,
  init: RequestInit = {}
): Promise<T> => {
  const url = buildUrl(path);
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init.headers ?? {})
    }
  });
  const isJson = res.headers.get('content-type')?.includes('application/json');
  const payload = isJson ? await res.json().catch(() => undefined) : undefined;
  if (!res.ok) {
    const err: ApiError = new Error((payload as any)?.detail || res.statusText || 'Request failed');
    err.status = res.status;
    err.detail = (payload as any)?.detail;
    err.payload = payload;
    throw err;
  }
  if (!isJson || payload === undefined) {
    const err: ApiError = new Error('Expected a JSON API response but received a different payload.');
    err.status = res.status;
    err.payload = payload;
    throw err;
  }
  return payload as T;
};

export const streamSse = async (
  path: string,
  init: RequestInit,
  handlers: {
    onDelta?: (delta: string) => void;
    onDone?: (payload: any) => void;
    onError?: (payload: any) => void;
  }
) => {
  const url = buildUrl(path);
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init.headers ?? {})
    }
  });

  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(text || res.statusText || 'Streaming request failed');
  }

  if (!res.body) {
    throw new Error('Streaming is not supported by the browser response');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sseEvent = '';
  let sseData = '';

  const handlePayload = (payload: any) => {
    const signal = String(payload.signal || payload.type || payload.event || '');
    if (
      signal === 'delta' ||
      signal.endsWith('_delta') ||
      signal === 'stream_delta' ||
      signal.endsWith('_stream_delta')
    ) {
      const delta =
        typeof payload.delta === 'string'
          ? payload.delta
          : typeof payload.text === 'string'
          ? payload.text
          : typeof payload.content === 'string'
          ? payload.content
          : '';
      if (delta) {
        handlers.onDelta?.(delta);
      }
    } else if (
      signal === 'done' ||
      signal.endsWith('_done') ||
      signal.endsWith('_success')
    ) {
      handlers.onDone?.(payload);
    } else if (
      signal === 'error' ||
      signal.endsWith('_error') ||
      signal.endsWith('_failed')
    ) {
      handlers.onError?.(payload);
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx = buffer.indexOf('\n');
      while (idx >= 0) {
        const rawLine = buffer.slice(0, idx);
        const line = rawLine.trim();
        buffer = buffer.slice(idx + 1);
        idx = buffer.indexOf('\n');
        if (!line) {
          if (sseData) {
            const payload = JSON.parse(sseData);
            if (sseEvent && !payload.signal) {
              payload.signal = sseEvent;
            }
            handlePayload(payload);
            sseEvent = '';
            sseData = '';
          }
          continue;
        }
        if (line.startsWith('event:')) {
          sseEvent = line.slice(6).trim();
          continue;
        }
        if (line.startsWith('data:')) {
          sseData += line.slice(5).trim();
          continue;
        }
        handlePayload(JSON.parse(line));
      }
    }
    const tail = buffer.trim();
    if (tail) {
      const payload = JSON.parse(tail);
      handlePayload(payload);
    } else if (sseData) {
      const payload = JSON.parse(sseData);
      if (sseEvent && !payload.signal) {
        payload.signal = sseEvent;
      }
      handlePayload(payload);
    }
  } finally {
    reader.releaseLock();
  }
};

export const api = {
  listConversations: async () => {
    const payload = await readJson<any>('/api/chat/conversations');
    const conversations =
      Array.isArray(payload)
        ? payload
        : payload && typeof payload === 'object'
        ? payload.conversations ?? payload.items ?? []
        : [];
    return { conversations: conversations.map(normalizeConversation) as ConversationSummary[] };
  },
  getConversation: (conversationId: number) =>
    readJson<{
      conversation_id: number;
      title: string;
      messages?: Array<{ id?: number; role: 'user' | 'assistant'; content?: string; prompt?: string; answer?: string; timestamp?: string; created_at?: string; answer_confidence?: string; answer_basis?: string; sources?: any[] }>;
      history?: Array<{ id?: number; role: 'user' | 'assistant'; content?: string; prompt?: string; answer?: string; timestamp?: string; created_at?: string; answer_confidence?: string; answer_basis?: string; sources?: any[] }>;
    }>(`/api/chat/conversations/${conversationId}`),
  renameConversation: (conversationId: number, title: string) =>
    readJson(`/api/chat/conversations/${conversationId}`, {
      method: 'PATCH',
      body: JSON.stringify({ title })
    }),
  deleteConversation: (conversationId: number) =>
    readJson(`/api/chat/conversations/${conversationId}`, { method: 'DELETE' }),
  listDocuments: async () => {
    const payload = await readJson<any>('/api/documents');
    const documents =
      Array.isArray(payload)
        ? payload
        : payload && typeof payload === 'object'
        ? payload.documents ?? payload.items ?? []
        : [];
    return { documents: documents.map(normalizeDocument) as DocumentSummary[] };
  },
  uploadDocuments: async (files: File[], legalBranch: LegalBranchChoice = 'all') => {
    const formData = new FormData();
    files.forEach(file => formData.append('files', file));
    formData.append('legal_branch', legalBranch);
    const url = buildUrl('/api/documents/upload');
    const res = await fetch(url, { method: 'POST', body: formData });
    const payload = await res.json().catch(() => undefined);
    if (!res.ok) {
      const err: ApiError = new Error((payload as any)?.detail || res.statusText || 'Upload failed');
      err.status = res.status;
      err.detail = (payload as any)?.detail;
      err.payload = payload;
      throw err;
    }
    return payload as DocumentUploadResult;
  },
  deleteDocument: (documentId: number) =>
    readJson(`/api/documents/${documentId}`, { method: 'DELETE' }),
  streamChat: (
    body: Record<string, unknown>,
    onDelta: (text: string) => void,
    onDone: (payload: any) => void,
    onError: (payload: any) => void
  ) => streamSse('/api/chat/stream', { method: 'POST', body: JSON.stringify(body) }, { onDelta, onDone, onError })
};
