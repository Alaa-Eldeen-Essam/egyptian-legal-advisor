export type RetrievalMode = 'hybrid' | 'documents' | 'web';
export type ProviderChoice = 'auto' | 'mistral' | 'gemini';
export type LegalBranchChoice =
  | 'all'
  | 'general'
  | 'family'
  | 'criminal_felony'
  | 'criminal_misdemeanor'
  | 'civil'
  | 'commercial'
  | 'labor'
  | 'administrative'
  | 'constitutional';

export interface ConversationSummary {
  conversation_id: number;
  title: string;
  created_at?: string;
  updated_at?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp?: string;
  isStreaming?: boolean;
  answerConfidence?: 'high' | 'medium' | 'low' | 'conflict' | 'insufficient';
  answerBasis?: 'official' | 'library' | 'supplementary' | 'mixed';
  sources?: SourceItem[];
}

export interface SourceItem {
  source_type?: 'document' | 'web';
  title?: string;
  source_url?: string;
  file_name?: string;
  page?: number;
  article_number?: string;
  law_number?: string;
  law_year?: string;
  court?: string;
  decision_number?: string;
  decision_date?: string;
  excerpt?: string;
  score?: number;
  legal_branch?: LegalBranchChoice;
  support_level?: 'authoritative' | 'strong_secondary' | 'informational' | 'reference';
  support_label?: string;
  content_scope?: 'full_page' | 'compacted_full_page';
  content_truncated?: boolean;
}

export interface DocumentSummary {
  document_id: number;
  filename: string;
  original_filename?: string;
  title?: string;
  page_count?: number;
  chunk_count?: number;
  extraction_mode?: string;
  created_at?: string;
  legal_branch?: LegalBranchChoice;
}

export interface DocumentUploadResult {
  document_ids: number[];
  page_count?: number;
  chunk_count?: number;
  extraction_mode?: string;
  applied_legal_branch?: LegalBranchChoice;
}
