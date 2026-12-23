variable "project_id" {
  description = "Project that holds GrantMatch's image registry, job identity and smoke job."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{4,28}[a-z0-9]$", var.project_id))
    error_message = "Supply a project ID, not a display name or a project number."
  }
}

variable "region" {
  description = "Region for the image registry and the Cloud Run job."
  type        = string
  default     = "us-central1"
}

variable "image" {
  description = "Container image for the smoke job. Leave empty until an image has been pushed; no job is created without one."
  type        = string
  default     = ""
}

variable "job_args" {
  description = "Arguments passed to the container. The default runs the offline demo with structured logs."
  type        = list(string)
  default     = ["--demo", "--trace"]
}

variable "enable_live_apis" {
  description = "Also enable the Vertex AI and Cloud DLP APIs that the optional live modes call from a developer machine."
  type        = bool
  default     = false
}

variable "developer_members" {
  description = "Principals, such as user:name@example.com, allowed to run the live modes against this project. Used only with enable_live_apis."
  type        = list(string)
  default     = []
}
