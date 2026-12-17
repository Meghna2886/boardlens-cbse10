output "service_url" {
  description = "HTTPS endpoint of the deployed BoardLens Cloud Run service."
  value       = google_cloud_run_v2_service.boardlens.uri
}

output "runtime_service_account" {
  description = "Least-privilege service account attached to Cloud Run."
  value       = google_service_account.runtime.email
}

output "gemini_secret_name" {
  description = "Full Secret Manager resource name (add a secret version via gcloud or console)."
  value       = google_secret_manager_secret.gemini_api_key.name
}

output "artifact_registry_repository" {
  description = "Artifact Registry repository ID."
  value       = google_artifact_registry_repository.boardlens.id
}
