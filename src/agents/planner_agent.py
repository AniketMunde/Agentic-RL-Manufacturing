"""Deterministic named-location parser returning a validated, grounded TaskPlan."""
from __future__ import annotations
import hashlib
import json
import re
from ..domain import Task, TaskPlan
from ..scenarios import DEFAULT_LOCATIONS, LocationRegistry


class PlannerAgent:
    def __init__(self, use_llm=False, llm_model=None, llm_api_key=None, *, registry=None):
        if use_llm:
            raise ValueError('Phase 1 supports deterministic grounding only; LLM execution is not enabled')
        self.registry = registry or LocationRegistry(DEFAULT_LOCATIONS)

    def plan(self, command: str) -> TaskPlan:
        if not isinstance(command, str) or not command.strip():
            raise ValueError('A nonempty manufacturing command is required')
        tasks = []
        for index, instruction in enumerate(re.split(r'[;\n]+', command.strip())):
            match = re.fullmatch(
                r'move\s+item\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+?)(?:\s+with\s+priority\s+([1-3]))?\.?',
                instruction.strip(), flags=re.IGNORECASE)
            if not match:
                raise ValueError('Expected: Move item <item> from <location> to <location> [with priority 1..3]')
            item, source, destination, priority = match.groups()
            tasks.append(Task(f'task-{index+1}', item.strip(), self.registry.resolve(source),
                              self.registry.resolve(destination), int(priority or 1)))
        tasks.sort(key=lambda t: t.priority, reverse=True)
        digest = hashlib.sha256(json.dumps([vars(t) for t in tasks], sort_keys=True).encode()).hexdigest()[:16]
        return TaskPlan('mission-' + digest, command.strip(), tuple(tasks))
