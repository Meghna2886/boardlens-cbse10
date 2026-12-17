variable "project_id" {
  description = "Google Cloud project ID for deploying BoardLens CBSE-10."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run v2 service name."
  type        = string
  default     = "boardlens-cbse10"
}

variable "artifact_repo_id" {
  description = "Artifact Registry Docker repository ID."
  type        = string
  default     = "boardlens"
}

variable "container_image" {
  description = "Full container image URI built from the root Dockerfile."
  type        = string
}

variable "gemini_secret_id" {
  description = "Secret Manager secret ID holding GEMINI_API_KEY (populate version out-of-band)."
  type        = string
  default     = "boardlens-gemini-api-key"
}

variable "use_vertexai" {
  description = "Route Gemini calls through Vertex AI instead of Google AI Studio."
  type        = bool
  default     = false
}

variable "max_instances" {
  description = "Maximum Cloud Run autoscaling instance count."
  type        = number
  default     = 2
}

variable "invoker_member" {
  description = "Optional IAM principal granted roles/run.invoker (leave empty to keep private)."
  type        = string
  default     = ""
}
