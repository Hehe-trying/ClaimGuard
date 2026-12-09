export type Outcome = "APPROVE" | "REVIEW" | "ESCALATE_SIU";
export type Decision = "APPROVE" | "ESCALATE_SIU";
export type DecidedBy = "integrity_check" | "fast_track" | "rules" | "model" | "agent" | "fallback";

export interface Provenance {
  model: string | null;
  prompt_version: string;
  thresholds_version: string;
  data_sha256: string;
}

export interface TriageResult {
  claim_id: string;
  run_id: string;
  mode: "rules" | "model" | "agent";
  triage_outcome: Outcome;
  decided_by: DecidedBy;
  fraud_score: number | null;
  model_score: number;
  llm_score: number | null;
  reasons: string[];
  cited_passage_ids: string[];
  dropped_citation_ids: string[];
  coverage_notes: string[];
  fallback: boolean;
  provenance: Provenance;
}

export type EvidenceSource =
  | "claim_facts"
  | "red_flags"
  | "model_score"
  | "policy_passages"
  | "similar_claims";

export interface EvidenceBlock {
  source: EvidenceSource;
  summary: string;
  signals: string[];
  score: number | null;
  items: Record<string, unknown>[];
}

export interface PolicyPassage {
  id: string;
  doc: string;
  state: string;
  page: number;
  heading: string;
  text: string;
  score: number | null;
}

export interface SimilarClaim {
  claim_id: string;
  situation: string;
  total_claim_amount: number;
  fraud_reported: boolean;
  score: number;
}

export interface ReviewPayload {
  claim_id: string;
  summary: string;
  evidence: EvidenceBlock[];
  assessment: TriageResult;
}

export interface PendingReview {
  thread_id: string;
  claim_id: string;
  paused_at: string;
  decided_by: DecidedBy;
  fraud_score: number | null;
  model_score: number;
  review_payload: ReviewPayload;
}

export interface ReviewDecision {
  decision: Decision;
  note: string;
  agrees_with_assessment: boolean | null;
}

export interface TriageRun {
  thread_id: string;
  result: TriageResult;
  pending_review: boolean;
  resolution: Outcome | null;
  review_decision: ReviewDecision | null;
  referral_packet: string | null;
}
