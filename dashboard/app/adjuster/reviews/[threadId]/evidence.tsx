import type {
  EvidenceBlock,
  EvidenceSource,
  PolicyPassage,
  SimilarClaim,
  TriageResult,
} from "@/lib/types";
import { OutcomeBadge, formatMoney } from "../../../ui";

const TITLES: Record<EvidenceSource, string> = {
  claim_facts: "Claim facts",
  red_flags: "Red flags",
  model_score: "Model score",
  policy_passages: "Policy passages",
  similar_claims: "Similar past claims",
};

export function Evidence({ blocks, cited }: { blocks: EvidenceBlock[]; cited: string[] }) {
  return (
    <>
      <h2 className="section">Evidence</h2>
      {blocks.map((block) => (
        <section key={block.source} className="card">
          <h3>{TITLES[block.source]}</h3>
          <p>{block.summary}</p>
          {block.source === "policy_passages" ? (
            <Passages passages={block.items as unknown as PolicyPassage[]} cited={cited} />
          ) : block.source === "similar_claims" ? (
            <SimilarClaims claims={block.items as unknown as SimilarClaim[]} />
          ) : (
            block.signals.length > 0 && (
              <ul>
                {block.signals.map((signal) => (
                  <li key={signal}>{signal}</li>
                ))}
              </ul>
            )
          )}
        </section>
      ))}
    </>
  );
}

function Passages({ passages, cited }: { passages: PolicyPassage[]; cited: string[] }) {
  return (
    <>
      {passages.map((passage) => (
        <details key={passage.id} className="passage">
          <summary>
            <code>{passage.id}</code> {passage.heading}{" "}
            <span className="muted">
              ({passage.doc}, page {passage.page})
            </span>
            {cited.includes(passage.id) && <span className="tag">cited</span>}
          </summary>
          <p>{passage.text}</p>
        </details>
      ))}
    </>
  );
}

function SimilarClaims({ claims }: { claims: SimilarClaim[] }) {
  return (
    <table>
      <thead>
        <tr>
          <th>Claim</th>
          <th>Situation</th>
          <th className="number">Amount</th>
          <th>Known outcome</th>
          <th className="number">Similarity</th>
        </tr>
      </thead>
      <tbody>
        {claims.map((claim) => (
          <tr key={claim.claim_id}>
            <td>{claim.claim_id}</td>
            <td>{claim.situation}</td>
            <td className="number">{formatMoney(claim.total_claim_amount)}</td>
            <td>{claim.fraud_reported ? "fraud reported" : "no fraud reported"}</td>
            <td className="number">{claim.score.toFixed(3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function Assessment({ result }: { result: TriageResult }) {
  const prov = result.provenance;
  return (
    <section className="card assessment">
      <h2>The agent&apos;s assessment</h2>
      <p>
        <OutcomeBadge outcome={result.triage_outcome} /> fraud score{" "}
        <strong>{result.fraud_score ?? "n/a"}</strong> · model score {result.model_score} · LLM
        score {result.llm_score ?? "n/a"} · decided by {result.decided_by}
      </p>
      {result.fallback && (
        <p className="warning">
          Every LLM attempt failed, so this claim was sent to REVIEW without an assessment.
        </p>
      )}
      {result.reasons.length > 0 && (
        <>
          <h3>Reasons</h3>
          <ul>
            {result.reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        </>
      )}
      {result.coverage_notes.length > 0 && (
        <>
          <h3>Coverage notes</h3>
          <ul>
            {result.coverage_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </>
      )}
      {result.dropped_citation_ids.length > 0 && (
        <p className="warning">
          Citations dropped because they weren&apos;t among the retrieved passages:{" "}
          {result.dropped_citation_ids.join(", ")}
        </p>
      )}
      <p className="muted small">
        Prompt {prov.prompt_version} · thresholds v{prov.thresholds_version} · model{" "}
        {prov.model ?? "none"}
      </p>
    </section>
  );
}
