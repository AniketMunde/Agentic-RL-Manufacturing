"""Planner agent for converting natural language instructions into tasks.

The planner agent interprets natural language commands provided by the
user and converts them into structured task descriptions that can be
executed by the executor agent. It can optionally leverage a large
language model (LLM) via LangChain when configured; otherwise, it
falls back to a simple rule-based parser for common phrasing.
"""

from __future__ import annotations

import re
from typing import List, Dict, Any, Optional

try:
    # Optional import for LLM integration
    from langchain.chat_models import ChatOpenAI
    from langchain.schema import HumanMessage
except ImportError:
    ChatOpenAI = None  # type: ignore


class PlannerAgent:
    """Converts natural language commands into structured task plans."""

    def __init__(
        self,
        use_llm: bool = False,
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
    ) -> None:
        self.use_llm = use_llm and ChatOpenAI is not None and llm_api_key is not None
        self.llm_model = llm_model or "gpt-3.5-turbo"
        self.llm_api_key = llm_api_key
        if self.use_llm:
            self.llm = ChatOpenAI(model_name=self.llm_model, openai_api_key=self.llm_api_key)
        else:
            self.llm = None

    def plan(self, command: str) -> List[Dict[str, Any]]:
        """Generate a plan from a natural language command.

        Parameters
        ----------
        command : str
            Natural language instruction describing the tasks to perform.

        Returns
        -------
        list of dict
            Structured task plans. Each task dict contains keys such as
            ``item``, ``source``, ``destination`` and ``priority``.
        """
        command = command.strip()
        if not command:
            return []
        if self.use_llm and self.llm is not None:
            # Use LLM to interpret command into structured JSON
            prompt = (
                "You are an AI planner for a manufacturing robot. "
                "Translate the following natural language instruction into a "
                "JSON array of tasks. Each task should be an object with keys: "
                "'item', 'source', 'destination', and 'priority' (integer).\n\n"
                f"Instruction: {command}\n\n"
                "Example output:\n"
                "[{\"item\": \"A\", \"source\": \"storage\", "
                "\"destination\": \"assembly\", \"priority\": 1}]"
            )
            response = self.llm([HumanMessage(content=prompt)])
            try:
                import json
                plan = json.loads(response.content)
                # Ensure each task has the correct keys
                valid_tasks = []
                for task in plan:
                    if all(k in task for k in ["item", "source", "destination", "priority"]):
                        valid_tasks.append(task)
                return valid_tasks
            except Exception:
                # Fallback to rule-based parser
                pass
        # Rule-based parsing: look for patterns like "Move item X from Y to Z"
        tasks: List[Dict[str, Any]] = []
        pattern = re.compile(
            r"move\s+item\s+(?P<item>\w+)\s+from\s+(?P<source>\w+)\s+to\s+(?P<dest>\w+)",
            re.IGNORECASE,
        )
        matches = pattern.finditer(command)
        for match in matches:
            item = match.group("item")
            src = match.group("source")
            dst = match.group("dest")
            tasks.append({"item": item, "source": src, "destination": dst, "priority": 1})
        return tasks