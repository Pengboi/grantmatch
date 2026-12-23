output "image_repository" {
  description = "Push the container image under this path, then pass the full reference as the image variable."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "runtime_service_account" {
  description = "Identity of the smoke job. It holds no roles."
  value       = google_service_account.runtime.email
}

output "smoke_job" {
  description = "Name of the Cloud Run job, or null until an image has been supplied."
  value       = one(google_cloud_run_v2_job.smoke[*].name)
}
