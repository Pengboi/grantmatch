# Infrastructure for GrantMatch

[Project overview](../../README.md) · [Evaluation and CI](../../docs/evaluation.md)

This Terraform configuration prepares one Google Cloud project for GrantMatch. It is optional: the offline project needs no cloud resources.

**Status:** the hosted workflow runs `terraform init -backend=false` and `terraform validate` on every push. The configuration has **not** been applied by the author, so no resource it describes has been created or tested. Applying it can incur charges.

## What it creates

| Resource | Purpose |
| --- | --- |
| Required services | Enables Artifact Registry, Cloud Run, Cloud Logging and IAM. |
| Artifact Registry repository `grantmatch` | Stores the container image built from the [Dockerfile](../../Dockerfile). |
| Service account `grantmatch-runtime` | Identity of the smoke job. It holds no roles. |
| Cloud Run job `grantmatch-smoke` | Runs the offline demo with structured logs. Created only when `image` is set. |
| Live-mode access (optional) | With `enable_live_apis`, enables Vertex AI and Cloud DLP and grants `developer_members` the three roles the live modes need. |

The job runs the offline demo, which makes no outbound call, so its identity needs no permission. The live modes run on a developer machine with that developer's own sign-in. They do not run in the job: the [Vertex adapter](../../grantmatch/vertex.py) accepts only local user credentials.

## Use it

You need Terraform 1.6 or later and permission to manage the project. Replace `YOUR_PROJECT_ID` with your project:

```bash
cd infra/terraform
terraform init
terraform plan -var project_id=YOUR_PROJECT_ID
terraform apply -var project_id=YOUR_PROJECT_ID
```

The first apply creates the registry and the identity, and prints `image_repository`. Build and push the image under that path with your usual container tooling. Then apply again with the full image reference to create the job:

```bash
terraform apply -var project_id=YOUR_PROJECT_ID -var image=IMAGE_REFERENCE
```

To prepare the project for the optional live modes, add both of these variables:

```bash
terraform apply -var project_id=YOUR_PROJECT_ID -var enable_live_apis=true -var 'developer_members=["user:YOUR_ACCOUNT"]'
```

State is local by default. It can contain your project ID, so Git ignores `*.tfstate`, `*.tfvars` and `.terraform/`. Run `terraform destroy` with the same variables to remove what you created.
