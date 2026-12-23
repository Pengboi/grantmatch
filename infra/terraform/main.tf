locals {
  base_services = [
    "artifactregistry.googleapis.com",
    "iam.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
  ]
  live_services = [
    "aiplatform.googleapis.com",
    "dlp.googleapis.com",
  ]
  services = toset(concat(local.base_services, var.enable_live_apis ? local.live_services : []))

  # What a developer needs to call Vertex AI and Cloud DLP with their own sign-in,
  # billed to this project. Nothing here is granted to the job.
  live_roles = [
    "roles/aiplatform.user",
    "roles/dlp.user",
    "roles/serviceusage.serviceUsageConsumer",
  ]
  live_members = var.enable_live_apis ? var.developer_members : []
  live_grants = {
    for pair in setproduct(local.live_roles, local.live_members) :
    "${pair[0]} ${pair[1]}" => { role = pair[0], member = pair[1] }
  }
}

resource "google_project_service" "required" {
  for_each = local.services

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "images" {
  project       = var.project_id
  location      = var.region
  repository_id = "grantmatch"
  format        = "DOCKER"
  description   = "Container images for the GrantMatch teaching agent."

  depends_on = [google_project_service.required]
}

# The smoke job runs the offline demo, which makes no outbound call. Cloud Run
# collects its structured log lines without help, so this identity holds no roles.
resource "google_service_account" "runtime" {
  project      = var.project_id
  account_id   = "grantmatch-runtime"
  display_name = "GrantMatch smoke job (no roles)"

  depends_on = [google_project_service.required]
}

resource "google_cloud_run_v2_job" "smoke" {
  count = var.image == "" ? 0 : 1

  project             = var.project_id
  name                = "grantmatch-smoke"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account = google_service_account.runtime.email
      max_retries     = 0
      timeout         = "120s"

      containers {
        image = var.image
        args  = var.job_args

        resources {
          limits = {
            cpu    = "1"
            memory = "512Mi"
          }
        }
      }
    }
  }

  depends_on = [google_project_service.required]
}

resource "google_project_iam_member" "developer" {
  for_each = local.live_grants

  project = var.project_id
  role    = each.value.role
  member  = each.value.member

  depends_on = [google_project_service.required]
}
