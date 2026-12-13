# Keep one make in charge of -k, shared setup and ordering even under an
# outer -j. The final prerequisite runs only after shared setup succeeds.
LOCAL_PROCESS_STAGES := $(filter release-verify-process-%,$(RELEASE_STAGES))
.PHONY: release-local-process
release-verify:
	@python3 scripts/run_release_verify.py "$(MAKE)" --no-print-directory -j1 $(filter-out $(LOCAL_PROCESS_STAGES),$(RELEASE_STAGES)) release-local-process

# V513-007 measured C longer than A and B combined. Give it the first
# slot. Shared prerequisites were already checked by the serial make.
release-local-process: require-database runtime-venv
	@"$(MAKE)" --no-print-directory -j2 -o require-database -o runtime-venv $(filter %-c,$(LOCAL_PROCESS_STAGES)) $(filter-out %-c,$(LOCAL_PROCESS_STAGES))
