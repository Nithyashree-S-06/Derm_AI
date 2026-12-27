import { AlertTriangle, Check, GitCompareArrows } from "lucide-react";
import { findConsensus } from "../services/consensus";
import type { ModelId, ModelResult } from "../types";

interface ConsensusBarProps {
  results: Record<ModelId, ModelResult>;
}

export function ConsensusBar({ results }: ConsensusBarProps) {
  const predictions = Object.values(results).flatMap((result) =>
    (result.status === "complete" || result.status === "review_required") &&
    result.prediction
      ? [result.prediction]
      : [],
  );

  if (predictions.length === 0) return null;

  const consensus = findConsensus(predictions);
  const allAgree = consensus?.count === 3 && predictions.length === 3;
  const title = allAgree
    ? "3/3 Models Agree"
    : consensus
      ? "2/3 Majority Match"
      : "No Consensus — Review Required";
  const averageConfidence =
    predictions.reduce((sum, prediction) => sum + prediction.confidence, 0) /
    predictions.length;
  const eligible = predictions.filter(
    (prediction) =>
      prediction.status === "complete" &&
      prediction.classMappingVerified &&
      prediction.classMappingId.length > 0,
  );
  const incompatibleMappings =
    new Set(eligible.map((prediction) => prediction.classMappingId)).size > 1;

  return (
    <section
      className={`consensus-bar${consensus ? " consensus-agree" : " consensus-review"}`}
      aria-live="polite"
    >
      <span className="consensus-icon">
        {allAgree ? (
          <Check size={18} />
        ) : consensus ? (
          <GitCompareArrows size={17} />
        ) : (
          <AlertTriangle size={17} />
        )}
      </span>
      <div className="consensus-copy">
        <strong>{title}</strong>
        <span>
          {consensus
            ? `Model consensus label: ${consensus.disease}. This is not a diagnosis.${incompatibleMappings ? " One model had an incompatible class mapping." : ""}`
            : incompatibleMappings
              ? "Model class mappings differ or the predictions do not match; review each model output."
              : "No shared disease label among accepted model outputs; review each model output."}
        </span>
      </div>
      <span className="consensus-divider" />
      <div className="consensus-confidence">
        <span>AVERAGE MODEL CONFIDENCE</span>
        <strong>{averageConfidence.toFixed(1)}<small>%</small></strong>
      </div>
    </section>
  );
}
