# Explicit Linux privilege lane. Ordinary release hosts must not receive root
# network permissions. Selection fails, rather than skips, without prerequisites.
OPENVPN_TEST_PYTHON ?= $(CURDIR)/runtime/.venv/bin/python
.PHONY: test-bridge-openvpn-linux
test-bridge-openvpn-linux:
	"$(OPENVPN_TEST_PYTHON)" -m unittest discover -s deploy/openvpn -p 'test_*.py'
	PYTHONPATH="$(CURDIR)/runtime/src" CONTRACTOR_TEST_OPENVPN=1 "$(OPENVPN_TEST_PYTHON)" scripts/openvpn_gate.py
