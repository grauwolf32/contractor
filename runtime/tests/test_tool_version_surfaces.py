"""Inspect the actual ADK declarations without reading shipped configuration."""

import ast
import asyncio
import inspect
import sys
from types import SimpleNamespace

from contractor_runtime.factories import built_in_factories
from contractor_runtime.toolsets.code_execution.tools import (
    CodeExecutionToolsetFactory,
    ExecCommandTool,
)
from contractor_runtime.toolsets.project_assistant.tools import ProjectAssistantFactory
from contractor_runtime.toolsets.review_summaries.tools import ReviewSummaryFactory
from contractor_runtime.toolsets.security_findings.trace import TraceFindingTool
from contractor_runtime.worker.function_tools import ContractorFunctionTool


def _description(cls):
    description = getattr(cls, "description", None) or cls.__dict__.get("__doc__")
    if isinstance(description, str):
        return description
    for node in ast.walk(ast.parse(inspect.getsource(inspect.getmodule(cls)))):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Assign)
                    and any(
                        isinstance(target, ast.Attribute) and target.attr == "__doc__"
                        for target in child.targets
                    )
                    and isinstance(child.value, ast.Constant)
                    and isinstance(child.value.value, str)
                ):
                    return child.value.value
    raise AssertionError(f"Missing description: {cls}")


def _check(schema):
    if isinstance(schema, dict):
        assert not {"revision", "expected_revision", "expected_source"} & set(
            schema.get("properties", {})
        )
        for value in schema.values():
            _check(value)
    elif isinstance(schema, list):
        for value in schema:
            _check(value)


def test_all_registered_model_tool_schemas_hide_technical_versions(tmp_path):
    factories = dict(built_in_factories(tmp_path).toolsets)
    factories["code-execution@1"] = CodeExecutionToolsetFactory()
    classes = {}
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("contractor_runtime.toolsets."):
            continue
        for cls in vars(module).values():
            if (
                inspect.isclass(cls)
                and cls.__module__ == module_name
                and any("__call__" in base.__dict__ for base in cls.__mro__)
            ):
                name = getattr(cls, "name", None)
                if isinstance(name, str):
                    classes.setdefault(name, set()).add(cls)
    for ref, factory in factories.items():
        # These factories bind the exported names when creating each instance.
        if isinstance(factory, (ProjectAssistantFactory, ReviewSummaryFactory)):
            isolated = type(factory)(lambda *_: None)
            selected = asyncio.run(
                isolated.create_selected(
                    selected=sorted(factory.exported_tools),
                    allocation_id="test",
                    runtime_settings=None,
                    resources=SimpleNamespace(assistant_trace=SimpleNamespace()),
                )
            )
            for name in factory.exported_tools:
                _check_declaration(
                    selected[name],
                    material_search=ref == ProjectAssistantFactory.ref and name == "find_materials",
                )
            continue
        for name in factory.exported_tools:
            candidates = classes[name]
            if name == "finding":
                candidates = {
                    TraceFindingTool if ref == "security-findings-trace@1" else factory.tool_class
                }
            for cls in candidates:
                owner = (
                    ExecCommandTool(SimpleNamespace(networked=False), None)
                    if cls is ExecCommandTool
                    else object.__new__(cls)
                )
                if cls is not ExecCommandTool:
                    owner.__name__, owner.__doc__ = name, _description(cls)
                _check_declaration(owner)


def _check_declaration(owner, *, material_search=False):
    schema = (
        ContractorFunctionTool(owner, logical_invocation_id=lambda _: "test")
        ._get_declaration()
        .parameters_json_schema
    )
    if material_search:
        # Project chat filters by the user's material revision. This single
        # top-level search field is part of the public read contract.
        properties = schema["properties"]
        assert properties["revision"]["type"] == "string"
        schema = {**schema, "properties": {k: v for k, v in properties.items() if k != "revision"}}
    _check(schema)
