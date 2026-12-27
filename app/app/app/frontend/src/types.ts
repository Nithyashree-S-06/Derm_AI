export const MODEL_IDS = ["dinov2", "dinov3", "siglipv2"] as const;

export type ModelId = (typeof MODEL_IDS)[number];
export type ModelStatus =
  | "idle"
  | "analyzing"
  | "complete"
  | "review_required"
  | "error";
export type AppView = "analyze" | "history";
export type ConnectionStatus = "checking" | "online" | "offline";

export interface ModelDefinition {
  id: ModelId;
  name: string;
  shortName: string;
}

export interface ModelPrediction {
  model: string;
  disease: string | null;
  diseaseId: string | null;
  confidence: number;
  confidenceThreshold: number;
  latencyMs: number;
  status: "complete" | "review_required";
  predictedClassIndex: number;
  topPredictions: TopPrediction[];
  modelVersion: string;
  classMappingVerified: boolean;
  classMappingId: string;
}

export interface TopPrediction {
  disease: string;
  diseaseId: string;
  classIndex: number;
  confidence: number;
}

export interface ModelResult {
  status: ModelStatus;
  prediction?: ModelPrediction;
  error?: string;
}

export interface ModelHealth {
  model: string;
  loaded: boolean;
  status: "online" | "offline";
  notebook_path: string;
  artifact_paths: string[];
  class_count: number;
  classes: string[];
  class_mapping_verified: boolean;
  class_mapping_id: string | null;
  confidence_threshold: number;
  model_version: string | null;
  preprocessing: string | null;
  dataset_directory: string | null;
  image_directory: string | null;
  split_configuration: string | null;
  architecture: string | null;
  class_mapping_source: string | null;
  input_dimensions: InputDimensions | null;
  error: string | null;
}

export interface InputDimensions {
  channels: number;
  height: number;
  width: number;
  feature_dimension: number;
}

export interface BackendHealth {
  status: "online" | "degraded";
  models: Record<ModelId, ModelHealth>;
  notebook_paths: Record<ModelId, string>;
}

export interface AnalysisRecord {
  id: string;
  filename: string;
  createdAt: Date;
  consensusDisease?: string;
  averageModelConfidence?: number;
}
