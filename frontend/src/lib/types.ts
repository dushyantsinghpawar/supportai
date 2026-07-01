export interface Cite {
  doc_id: string;
  text: string;
  score: number;
  sim?: number;
  rerank_score?: number | null;
}

export interface AskResponse {
  answer: string;
  expanded_query: string;
  cites: Cite[];
}

export interface Turn {
  question: string;
  answer?: string;
  cites?: Cite[];
  loading?: boolean;
  error?: string;
}
