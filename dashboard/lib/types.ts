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

export type Severity = "Trivial Damage" | "Minor Damage" | "Major Damage" | "Total Loss";
export type ClaimSource = "dataset" | "new";
export type RunStatus = "pending" | "decided";
export type ClaimStatus = "received" | "pending" | "decided";
export type Mode = "rules" | "model" | "agent";

export const CLAIM_STATUSES: ClaimStatus[] = ["received", "pending", "decided"];
export const RESOLUTIONS: Decision[] = ["APPROVE", "ESCALATE_SIU"];
export const DECIDERS: (DecidedBy | "adjuster")[] = [
  "integrity_check",
  "fast_track",
  "rules",
  "model",
  "agent",
  "fallback",
  "adjuster",
];
export const SOURCES: ClaimSource[] = ["dataset", "new"];

export interface RunRecord {
  thread_id: string;
  claim_id: string;
  source: ClaimSource;
  mode: Mode;
  incident_severity: Severity;
  policy_state: string;
  triage_outcome: Outcome;
  decided_by: DecidedBy;
  fraud_score: number | null;
  model_score: number;
  status: RunStatus;
  resolution: Outcome | null;
  review_decision: Decision | null;
  review_note: string | null;
  reviewed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ClaimSummary {
  claim_id: string;
  source: ClaimSource;
  status: ClaimStatus;
  incident_severity: Severity;
  policy_state: string;
  received_at: string;
  latest_run: RunRecord | null;
}

export interface ClaimList {
  counts: Record<string, number>;
  claims: ClaimSummary[];
}

export interface ClaimFacts {
  incident_type: string;
  collision_type: string | null;
  incident_severity: Severity;
  authorities_contacted: string;
  police_report_available: boolean | null;
  witnesses: number;
  bodily_injuries: number;
  number_of_vehicles_involved: number;
  property_damage: boolean | null;
  incident_hour_of_the_day: number;
  incident_date: string;
  total_claim_amount: number;
  injury_claim: number;
  property_claim: number;
  vehicle_claim: number;
  policy_bind_date: string;
  policy_csl: string;
  policy_deductable: number;
  policy_annual_premium: number;
  auto_make: string;
  auto_model: string;
  auto_year: number;
}

export interface ClaimRecord {
  claim_id: string;
  source: ClaimSource;
  policy_state: string;
  received_at: string | null;
  facts: ClaimFacts;
  runs: RunRecord[];
  latest: TriageRun | null;
  review_payload: ReviewPayload | null;
}

export interface FormOptions {
  incident_type: string[];
  collision_type: string[];
  incident_severity: string[];
  authorities_contacted: string[];
  policy_state: string[];
  policy_csl: string[];
  policy_deductable: number[];
  auto_models: Record<string, string[]>;
  auto_year_min: number;
  auto_year_max: number;
  ranges: Record<string, [number, number]>;
}

export interface NewClaim {
  incident_type: string;
  collision_type: string | null;
  incident_severity: Severity;
  authorities_contacted: string;
  police_report_available: boolean | null;
  witnesses: number;
  bodily_injuries: number;
  number_of_vehicles_involved: number;
  property_damage: boolean | null;
  incident_hour_of_the_day: number;
  incident_date: string;
  injury_claim: number;
  property_claim: number;
  vehicle_claim: number;
  policy_bind_date: string;
  policy_csl: string;
  policy_deductable: number;
  policy_annual_premium: number;
  auto_make: string;
  auto_model: string;
  auto_year: number;
  policy_state: string;
}

export interface ClaimStatusView {
  claim_id: string;
  received_at: string;
  status: "Received" | "Approved" | "In review";
}
