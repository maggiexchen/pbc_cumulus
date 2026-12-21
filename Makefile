# Azure ML commands, following end-to-end-forecasting's Makefile.
# All variables in UPPER_CAPS come from config.env (copy config.env.example).
# Lines as `<target>: var=val` define defaults for arguments passed on the command line.
-include config.env

OUTPUT_DATASTORE ?= italynorthdata_outputs
# Azure CLI: from PATH, else the one installed in end-to-end-forecasting's .venv.
E2E_DIR ?= ../end-to-end-forecasting
AZ ?= $(or $(shell command -v az),$(E2E_DIR)/.venv/bin/az)

SHELL := /bin/bash

.ONESHELL:

.PHONY: login
login:
	@$(AZ) account show > /dev/null 2>&1 && echo "You are logged into Azure CLI." && exit 0
	$(AZ) login --use-device-code
	$(AZ) account set --subscription $(AZURE_SUBSCRIPTION_ID)

# Register the pbc-cumulus environment (a new version each time the conda file changes).
.PHONY: create-environment
create-environment: env-file=azureml/environment.yaml
create-environment:
	$(AZ) ml environment create \
		--file $(env-file) \
		--subscription $(AZURE_SUBSCRIPTION_ID) \
		--resource-group $(RESOURCE_GROUP) \
		--workspace-name $(WORKSPACE) \
		--query "{name:name,version:version}" --output tsv

# Copy a clean snapshot of src/ to upload with the job (no venvs, data or caches).
.PHONY: isolate-code-azureml
isolate-code-azureml: tmp-root=/tmp/pbc_cumulus
isolate-code-azureml:
	@echo "Isolating code for Azure ML..."
	@rm -rf $(tmp-root)/azureml-job-context
	@mkdir -p $(tmp-root)/azureml-job-context
	@cp -r src $(tmp-root)/azureml-job-context/
	@find $(tmp-root)/azureml-job-context/ -type d \( -name "__pycache__" -o -name "*egg-info" \) -prune -exec rm -rf {} +
	@echo "Code isolated in '$(tmp-root)/azureml-job-context/' directory."

# Submit a job. Outputs go to azureml://datastores/<datastore>/paths/<path>, where
# path defaults to the job name and datastore to OUTPUT_DATASTORE.
#   make create-job file=azureml/<job>.yaml [job-name=] [datastore=] [path=] [compute=] [set=]
# set= takes space-separated overrides, each passed to az as --set, e.g.
#   set="inputs.horizon=22 inputs.target_dates=202101"
.PHONY: create-job
create-job: file=
create-job: job-name=
create-job: path=
create-job: datastore=$(OUTPUT_DATASTORE)
create-job: compute=
create-job: set=
create-job: isolate-code-azureml
create-job:
	@if [[ -z "$(file)" ]]; then echo "error: file= is required" >&2; exit 1; fi
	@echo "Creating Azure ML job with file '$(file)' in resource group '$(RESOURCE_GROUP)' and workspace '$(WORKSPACE)'..."
	@if [[ -z "$(job-name)" ]]; then \
		FINAL_JOB_NAME="pbc-$$(basename $(file) .yaml | tr '_' '-')-$$(date +%Y%m%d-%H%M%S)"; \
	else \
		FINAL_JOB_NAME="$(job-name)"; \
	fi; \
	if [[ -z "$(path)" ]]; then \
		FINAL_PATH="azureml://datastores/$(datastore)/paths/$$FINAL_JOB_NAME"; \
	else \
		FINAL_PATH="azureml://datastores/$(datastore)/paths/$(path)"; \
	fi; \
	echo "Job name: $$FINAL_JOB_NAME"; \
	echo "Output path: $$FINAL_PATH"; \
	$(AZ) ml job create \
		--file $(file) \
		--subscription $(AZURE_SUBSCRIPTION_ID) \
		--resource-group $(RESOURCE_GROUP) \
		--workspace-name $(WORKSPACE) \
		--set environment_variables.JOB_NAME=$${FINAL_JOB_NAME} \
		--set outputs.azureml.path=$${FINAL_PATH} \
		--set name=$${FINAL_JOB_NAME} \
		$(if $(compute),--set compute="$(compute)") \
		$(foreach s,$(set),--set $(s)) \
		--query "services.Studio.endpoint" --output tsv && \
		echo "Azure ML job created successfully!"
