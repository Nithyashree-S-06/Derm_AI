import type { ModelPrediction } from "../types";

export interface ConsensusMatch {
  disease: string;
  count: number;
  mappingId: string;
}

export function findConsensus(
  predictions: ModelPrediction[],
): ConsensusMatch | undefined {
  const matches = new Map<
    string,
    Map<string, { disease: string; count: number }>
  >();
  for (const prediction of predictions) {
    if (
      prediction.status !== "complete" ||
      prediction.disease === null ||
      prediction.diseaseId === null ||
      !prediction.classMappingVerified ||
      !prediction.classMappingId
    ) {
      continue;
    }
    const mapping = matches.get(prediction.classMappingId) ?? new Map();
    const existing = mapping.get(prediction.diseaseId);
    mapping.set(prediction.diseaseId, {
      disease: existing?.disease ?? prediction.disease,
      count: (existing?.count ?? 0) + 1,
    });
    matches.set(prediction.classMappingId, mapping);
  }

  for (const [mappingId, mapping] of matches) {
    const majority = [...mapping.values()].find((entry) => entry.count >= 2);
    if (majority) return { ...majority, mappingId };
  }
  return undefined;
}
