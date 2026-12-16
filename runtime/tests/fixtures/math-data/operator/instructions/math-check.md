Run `python3 -I -B probe.py > evidence.json` in the workspace.
Only on success, publish `report.json` as `builder/check_report` with
media type `application/json`. Stop on any error.
